"""Layer 6 (Ablations): Systematic multi-seed ablation runner for SentinelFL."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from sentinelfl.layer1_data import (
    BENIGN_LABEL,
    HOLDOUT_ATTACK_CLASSES,
    LABEL_COLUMN,
    ORG_IDS,
    PartitionedDataset,
    build_epoch_stream,
    load_sample_dataset,
    partition_benign_non_iid,
)
from sentinelfl.layer4_privacy import SUPPORTED_EPSILONS
from sentinelfl.layer5_corroboration import DEFAULT_M_MIN
from sentinelfl.layer6_evaluation.metrics import (
    build_benign_val_epochs,
    compute_tier1_metrics,
    evaluate_single_run,
    fit_org_models,
    precompute_stream,
)

FULL_4MODEL_DETECTORS: dict[str, str] = {
    "org_1": "if",
    "org_2": "pca",
    "org_3": "sparse_ae",
    "org_4": "masked_ae",
    "org_5": "if",
}

DETECTOR_HETEROGENEITY_CONFIGS: dict[str, dict[str, str]] = {
    "classical_2model": {
        "org_1": "if",
        "org_2": "if",
        "org_3": "if",
        "org_4": "pca",
        "org_5": "pca",
    },
    "neural_ae_2model": {
        "org_1": "sparse_ae",
        "org_2": "sparse_ae",
        "org_3": "sparse_ae",
        "org_4": "masked_ae",
        "org_5": "masked_ae",
    },
    "full_4model": dict(FULL_4MODEL_DETECTORS),
}

DEFAULT_ABLATION_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_ABLATION_EPSILONS: tuple[float, ...] = SUPPORTED_EPSILONS
DEFAULT_K_VALUES: tuple[int, ...] = (2, 3)
DEFAULT_TAU_VALUES: tuple[float, ...] = (0.35, 0.65, 0.80, 0.90, 0.95)
DEFAULT_CONTAMINATION_RATES: tuple[float, ...] = (0.0, 0.02, 0.05)

_AGG_METRICS: tuple[str, ...] = (
    "local_precision",
    "local_recall",
    "local_f1",
    "local_fpr",
    "coordinated_attack_recall",
    "recall_B_shared",
    "recall_D_holdout",
    "fer_A_benign_drift",
    "collision_rate_C_unrelated",
    "alert_amplification",
    "bytes_per_epoch",
)


def _aggregate_runs(df_runs: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate multi-seed ablation runs into mean/std summary rows."""
    agg_spec = {col: ["mean", "std"] for col in _AGG_METRICS}
    summary = df_runs.groupby(list(group_cols), sort=False).agg(agg_spec).reset_index()
    summary.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary.columns.to_flat_index()
    ]
    return summary


def inject_train_contamination(
    dataset: PartitionedDataset,
    contamination_rate: float,
    seed: int = 42,
) -> PartitionedDataset:
    """Return a PartitionedDataset copy with attack rows injected into each org's train split.

    Replaces `round(rate * len(train))` benign train indices per org with known (non-holdout)
    attack indices while leaving `val` and `test` splits completely untouched.
    """
    if not (0.0 <= contamination_rate < 1.0):
        raise ValueError(f"contamination_rate must be in [0, 1), got {contamination_rate}")

    if contamination_rate == 0.0:
        return dataset

    rng = np.random.default_rng(seed)
    labels = dataset.df[LABEL_COLUMN].to_numpy()
    holdout_set = set(HOLDOUT_ATTACK_CLASSES)
    known_attack_mask = (labels != BENIGN_LABEL) & (~np.isin(labels, list(holdout_set)))
    attack_pool = np.flatnonzero(known_attack_mask)
    if len(attack_pool) == 0:
        raise RuntimeError("No known attack rows available for contamination injection.")

    new_splits: dict[str, dict[str, np.ndarray]] = {}
    for org_id in ORG_IDS:
        train_idx = dataset.org_splits[org_id]["train"].copy()
        n_contam = int(round(contamination_rate * len(train_idx)))
        if n_contam > 0:
            replace_pos = rng.choice(len(train_idx), size=n_contam, replace=False)
            sampled_attacks = rng.choice(
                attack_pool, size=n_contam, replace=len(attack_pool) < n_contam
            )
            train_idx[replace_pos] = sampled_attacks

        new_splits[org_id] = {
            "train": train_idx,
            "val": dataset.org_splits[org_id]["val"].copy(),
            "test": dataset.org_splits[org_id]["test"].copy(),
        }

    return PartitionedDataset(
        df=dataset.df,
        org_splits=new_splits,
        org_profiles=dataset.org_profiles,
        seed=dataset.seed,
    )


def _precompute_for_seeds(
    dataset: PartitionedDataset,
    detector_map: Mapping[str, str],
    seeds: Sequence[int],
    epoch_size: int,
    epochs_per_scenario: int,
    attack_fraction: float,
    target_fpr: float,
    model_seed: int = 42,
) -> tuple[
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    dict[int, tuple[list[Any], dict[str, float]]],
]:
    """Fit org models once and cache precomputed streams across all evaluation seeds."""
    detectors, profilers = fit_org_models(
        dataset, target_fpr=target_fpr, random_state=model_seed, detector_map=detector_map
    )
    val_prof, val_score = build_benign_val_epochs(
        dataset, detectors, profilers, epoch_size=epoch_size
    )
    streams_by_seed: dict[int, tuple[list[Any], dict[str, float]]] = {}
    for seed in seeds:
        stream = build_epoch_stream(
            dataset=dataset,
            seed=seed,
            epoch_size=epoch_size,
            epochs_per_scenario=epochs_per_scenario,
            attack_fraction=attack_fraction,
        )
        precomputed = precompute_stream(stream, detectors=detectors, profilers=profilers)
        tier1 = compute_tier1_metrics(precomputed)
        streams_by_seed[seed] = (precomputed, tier1)
    return val_prof, val_score, streams_by_seed


def run_detector_heterogeneity_ablation(
    dataset: PartitionedDataset,
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    epsilon: float = 2.0,
    k: int = 3,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
    configs: Mapping[str, Mapping[str, str]] = DETECTOR_HETEROGENEITY_CONFIGS,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Ablation 1: Compare classical 2-model, neural AE 2-model, and full 4-model mixes."""
    raw_runs: list[dict[str, Any]] = []
    for config_name, detector_map in configs.items():
        val_prof, val_score, streams_by_seed = _precompute_for_seeds(
            dataset, detector_map, seeds, epoch_size, epochs_per_scenario, attack_fraction, target_fpr
        )
        for seed in seeds:
            precomputed, tier1 = streams_by_seed[seed]
            row = evaluate_single_run(
                precomputed, val_prof, val_score,
                baseline="dp_profile", epsilon=epsilon, k=k, seed=seed,
                m_min=m_min, tier1_metrics=tier1,
            )
            row["ablation"] = "detector_heterogeneity"
            row["variant"] = config_name
            raw_runs.append(row)

    summary_df = _aggregate_runs(pd.DataFrame(raw_runs), ["ablation", "variant", "epsilon", "k"])
    return raw_runs, summary_df


def run_epsilon_sweep_ablation(
    dataset: PartitionedDataset,
    detector_map: Mapping[str, str] = FULL_4MODEL_DETECTORS,
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    epsilons: Sequence[float] = DEFAULT_ABLATION_EPSILONS,
    k: int = 3,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
    precomputed_cache: tuple[Any, Any, dict[int, Any]] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Ablation 2: Privacy budget epsilon sweep across {0.5, 1.0, 2.0, 5.0, 10.0, inf}."""
    if precomputed_cache is None:
        val_prof, val_score, streams_by_seed = _precompute_for_seeds(
            dataset, detector_map, seeds, epoch_size, epochs_per_scenario, attack_fraction, target_fpr
        )
    else:
        val_prof, val_score, streams_by_seed = precomputed_cache

    raw_runs: list[dict[str, Any]] = []
    for eps in epsilons:
        for seed in seeds:
            precomputed, tier1 = streams_by_seed[seed]
            row = evaluate_single_run(
                precomputed, val_prof, val_score,
                baseline="dp_profile", epsilon=eps, k=k, seed=seed,
                m_min=m_min, tier1_metrics=tier1,
            )
            row["ablation"] = "privacy_epsilon_sweep"
            row["variant"] = f"eps={row['epsilon']}"
            raw_runs.append(row)

    summary_df = _aggregate_runs(pd.DataFrame(raw_runs), ["ablation", "variant", "epsilon", "k"])
    return raw_runs, summary_df


def run_clique_tau_ablation(
    dataset: PartitionedDataset,
    detector_map: Mapping[str, str] = FULL_4MODEL_DETECTORS,
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    tau_values: Sequence[float] = DEFAULT_TAU_VALUES,
    epsilon: float = 2.0,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
    precomputed_cache: tuple[Any, Any, dict[int, Any]] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Ablation 3: Clique size k and similarity threshold tau_sim sweep across Scenarios B & C."""
    if precomputed_cache is None:
        val_prof, val_score, streams_by_seed = _precompute_for_seeds(
            dataset, detector_map, seeds, epoch_size, epochs_per_scenario, attack_fraction, target_fpr
        )
    else:
        val_prof, val_score, streams_by_seed = precomputed_cache

    raw_runs: list[dict[str, Any]] = []
    for k in k_values:
        for tau_sim in tau_values:
            for seed in seeds:
                precomputed, tier1 = streams_by_seed[seed]
                row = evaluate_single_run(
                    precomputed, val_prof, val_score,
                    baseline="dp_profile", epsilon=epsilon, k=k, seed=seed,
                    m_min=m_min, tier1_metrics=tier1, tau_sim=tau_sim,
                )
                row["ablation"] = "clique_k_tau_sim"
                row["variant"] = f"k={k},tau={tau_sim:.2f}"
                row["tau_sim"] = float(tau_sim)
                raw_runs.append(row)

    summary_df = _aggregate_runs(
        pd.DataFrame(raw_runs), ["ablation", "variant", "epsilon", "k", "tau_sim"]
    )
    return raw_runs, summary_df


def run_contamination_ablation(
    dataset: PartitionedDataset,
    detector_map: Mapping[str, str] = FULL_4MODEL_DETECTORS,
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    contamination_rates: Sequence[float] = DEFAULT_CONTAMINATION_RATES,
    epsilon: float = 2.0,
    k: int = 3,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Ablation 4: Benign training contamination robustness at 0%, 2%, and 5%."""
    raw_runs: list[dict[str, Any]] = []
    for rate in contamination_rates:
        contam_ds = inject_train_contamination(dataset, contamination_rate=rate, seed=42)
        val_prof, val_score, streams_by_seed = _precompute_for_seeds(
            contam_ds, detector_map, seeds, epoch_size, epochs_per_scenario, attack_fraction, target_fpr
        )
        for seed in seeds:
            precomputed, tier1 = streams_by_seed[seed]
            row = evaluate_single_run(
                precomputed, val_prof, val_score,
                baseline="dp_profile", epsilon=epsilon, k=k, seed=seed,
                m_min=m_min, tier1_metrics=tier1,
            )
            row["ablation"] = "train_contamination"
            row["variant"] = f"contam={int(round(rate * 100))}%"
            row["contamination_rate"] = float(rate)
            raw_runs.append(row)

    summary_df = _aggregate_runs(
        pd.DataFrame(raw_runs), ["ablation", "variant", "epsilon", "k", "contamination_rate"]
    )
    return raw_runs, summary_df


def run_all_ablations(
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    epsilons: Sequence[float] = DEFAULT_ABLATION_EPSILONS,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    tau_values: Sequence[float] = DEFAULT_TAU_VALUES,
    contamination_rates: Sequence[float] = DEFAULT_CONTAMINATION_RATES,
    default_epsilon: float = 2.0,
    default_k: int = 3,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
    sample_path: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run all 4 panel-requested multi-seed ablations and return structured results + DataFrame."""
    df = load_sample_dataset(sample_path)
    dataset = partition_benign_non_iid(df=df, seed=42, use_cache=True)

    # Cache the full 4-model precomputed streams once so Ablations 2 & 3 reuse them.
    full4_cache = _precompute_for_seeds(
        dataset, FULL_4MODEL_DETECTORS, seeds, epoch_size, epochs_per_scenario, attack_fraction, target_fpr
    )

    raw_het, sum_het = run_detector_heterogeneity_ablation(
        dataset, seeds=seeds, epsilon=default_epsilon, k=default_k,
        epoch_size=epoch_size, epochs_per_scenario=epochs_per_scenario,
        attack_fraction=attack_fraction, target_fpr=target_fpr, m_min=m_min,
    )
    raw_eps, sum_eps = run_epsilon_sweep_ablation(
        dataset, detector_map=FULL_4MODEL_DETECTORS, seeds=seeds, epsilons=epsilons, k=default_k,
        epoch_size=epoch_size, epochs_per_scenario=epochs_per_scenario,
        attack_fraction=attack_fraction, target_fpr=target_fpr, m_min=m_min,
        precomputed_cache=full4_cache,
    )
    raw_tau, sum_tau = run_clique_tau_ablation(
        dataset, detector_map=FULL_4MODEL_DETECTORS, seeds=seeds, k_values=k_values,
        tau_values=tau_values, epsilon=default_epsilon,
        epoch_size=epoch_size, epochs_per_scenario=epochs_per_scenario,
        attack_fraction=attack_fraction, target_fpr=target_fpr, m_min=m_min,
        precomputed_cache=full4_cache,
    )
    raw_con, sum_con = run_contamination_ablation(
        dataset, detector_map=FULL_4MODEL_DETECTORS, seeds=seeds,
        contamination_rates=contamination_rates, epsilon=default_epsilon, k=default_k,
        epoch_size=epoch_size, epochs_per_scenario=epochs_per_scenario,
        attack_fraction=attack_fraction, target_fpr=target_fpr, m_min=m_min,
    )

    combined_df = pd.concat([sum_het, sum_eps, sum_tau, sum_con], ignore_index=True, sort=False)
    payload: dict[str, Any] = {
        "config": {
            "seeds": list(seeds),
            "default_epsilon": float(default_epsilon),
            "default_k": int(default_k),
            "epsilons": ["inf" if e == float("inf") else float(e) for e in epsilons],
            "k_values": list(k_values),
            "tau_values": [float(t) for t in tau_values],
            "contamination_rates": [float(c) for c in contamination_rates],
            "detector_heterogeneity_configs": {
                name: dict(cfg) for name, cfg in DETECTOR_HETEROGENEITY_CONFIGS.items()
            },
            "epoch_size": int(epoch_size),
            "epochs_per_scenario": int(epochs_per_scenario),
            "attack_fraction": float(attack_fraction),
            "target_fpr": float(target_fpr),
            "m_min": float(m_min),
        },
        "ablations": {
            "detector_heterogeneity": {
                "summary": sum_het.to_dict(orient="records"),
                "raw_runs": raw_het,
            },
            "privacy_epsilon_sweep": {
                "summary": sum_eps.to_dict(orient="records"),
                "raw_runs": raw_eps,
            },
            "clique_k_tau_sim": {
                "summary": sum_tau.to_dict(orient="records"),
                "raw_runs": raw_tau,
            },
            "train_contamination": {
                "summary": sum_con.to_dict(orient="records"),
                "raw_runs": raw_con,
            },
        },
    }
    return payload, combined_df
