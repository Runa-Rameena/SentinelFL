"""Layer 6 (Evaluation Metrics): Tier 1 local & Tier 2 coordinated evaluation harness."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from sentinelfl.layer1_data import (
    BENIGN_LABEL,
    ORG_DETECTORS,
    ORG_IDS,
    SCENARIO_NAMES,
    PartitionedDataset,
    SynchronizedEpoch,
    build_epoch_stream,
    load_sample_dataset,
    partition_benign_non_iid,
)
from sentinelfl.layer2_detectors import BaseOrgDetector, create_detector
from sentinelfl.layer3_profiling import UnifiedECDFProfiler
from sentinelfl.layer4_privacy import (
    DEFAULT_DELTA,
    SENSITIVITY_L2,
    SUPPORTED_EPSILONS,
    DPMechanism,
    DPRelease,
    compute_epoch_sum,
    compute_score_epoch_sum,
)
from sentinelfl.layer5_corroboration import (
    BASELINE_NAMES,
    DEFAULT_CALIBRATION_QUANTILE,
    DEFAULT_M_MIN,
    CentralCoordinator,
    CoordinationDecision,
)


@dataclass(frozen=True)
class PrecomputedOrgEpoch:
    """Cached Stage 1 & Stage 2 outputs for one org in one synchronized epoch."""

    org_id: str
    alerts: np.ndarray
    calibrated_scores: np.ndarray
    profiles: np.ndarray
    raw_profile_sum: np.ndarray
    raw_score_sum: np.ndarray
    raw_alert_count: int
    y_true: np.ndarray


@dataclass(frozen=True)
class PrecomputedEpoch:
    """Cached Stage 1 & Stage 2 outputs for all 5 orgs in one synchronized epoch."""

    epoch_id: int
    scenario: str
    ground_truth_coordinated: bool
    orgs: dict[str, PrecomputedOrgEpoch]


def fit_org_models(
    dataset: PartitionedDataset,
    target_fpr: float = 0.015,
    random_state: int = 42,
    detector_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, BaseOrgDetector], dict[str, UnifiedECDFProfiler]]:
    """Fit per-org heterogeneous detectors and unified ECDF profilers on local train/val."""
    detectors: dict[str, BaseOrgDetector] = {}
    profilers: dict[str, UnifiedECDFProfiler] = {}
    active_map = ORG_DETECTORS if detector_map is None else detector_map

    for idx, org_id in enumerate(ORG_IDS):
        train_df = dataset.get_org_split(org_id, "train")
        val_df = dataset.get_org_split(org_id, "val")

        detector = create_detector(
            kind=active_map[org_id],
            target_fpr=target_fpr,
            random_state=random_state + idx,
            org_id=org_id,
        )
        detector.fit(train_df, val_df)

        profiler = UnifiedECDFProfiler(preprocessor=detector.preprocessor)
        profiler.fit(train_df)

        detectors[org_id] = detector
        profilers[org_id] = profiler

    return detectors, profilers


def precompute_stream(
    stream: Sequence[SynchronizedEpoch],
    detectors: Mapping[str, BaseOrgDetector],
    profilers: Mapping[str, UnifiedECDFProfiler],
) -> list[PrecomputedEpoch]:
    """Run Stage 1 detectors and Stage 2 profilers once per epoch for fast evaluation."""
    precomputed: list[PrecomputedEpoch] = []
    for epoch in stream:
        org_outputs: dict[str, PrecomputedOrgEpoch] = {}
        for org_id, org_epoch in epoch.orgs.items():
            detector = detectors[org_id]
            profiler = profilers[org_id]

            scores = detector.score(org_epoch.X)
            alerts = detector.alerts_from_scores(scores)
            cal_scores = detector.calibrate_scores(scores)
            profiles = profiler.transform(org_epoch.X)

            raw_prof_sum = compute_epoch_sum(alerts=alerts, profiles=profiles)
            raw_score_sum = compute_score_epoch_sum(alerts=alerts, calibrated_scores=cal_scores)
            y_true = org_epoch.labels != BENIGN_LABEL

            org_outputs[org_id] = PrecomputedOrgEpoch(
                org_id=org_id,
                alerts=alerts,
                calibrated_scores=cal_scores,
                profiles=profiles,
                raw_profile_sum=raw_prof_sum,
                raw_score_sum=raw_score_sum,
                raw_alert_count=int(alerts.sum()),
                y_true=y_true,
            )

        precomputed.append(
            PrecomputedEpoch(
                epoch_id=epoch.epoch_id,
                scenario=epoch.scenario,
                ground_truth_coordinated=epoch.ground_truth_coordinated,
                orgs=org_outputs,
            )
        )
    return precomputed


def build_benign_val_epochs(
    dataset: PartitionedDataset,
    detectors: Mapping[str, BaseOrgDetector],
    profilers: Mapping[str, UnifiedECDFProfiler],
    epoch_size: int = 200,
    max_epochs: int = 8,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    """Build disjoint benign validation epochs for calibrating DP coordinator thresholds."""
    min_val_len = min(len(dataset.org_splits[org_id]["val"]) for org_id in ORG_IDS)
    n_epochs = min(max_epochs, min_val_len // epoch_size)
    if n_epochs < 1:
        return [], []

    raw_profile_epochs: list[dict[str, np.ndarray]] = []
    raw_score_epochs: list[dict[str, np.ndarray]] = []

    val_dfs = {org_id: dataset.get_org_split(org_id, "val") for org_id in ORG_IDS}
    for ep in range(n_epochs):
        start = ep * epoch_size
        end = start + epoch_size
        prof_epoch: dict[str, np.ndarray] = {}
        score_epoch: dict[str, np.ndarray] = {}
        for org_id in ORG_IDS:
            sub = val_dfs[org_id].iloc[start:end]
            scores = detectors[org_id].score(sub)
            alerts = detectors[org_id].alerts_from_scores(scores)
            cal_scores = detectors[org_id].calibrate_scores(scores)
            profiles = profilers[org_id].transform(sub)
            prof_epoch[org_id] = compute_epoch_sum(alerts=alerts, profiles=profiles)
            score_epoch[org_id] = compute_score_epoch_sum(
                alerts=alerts, calibrated_scores=cal_scores
            )
        raw_profile_epochs.append(prof_epoch)
        raw_score_epochs.append(score_epoch)

    return raw_profile_epochs, raw_score_epochs


def compute_tier1_metrics(precomputed_stream: Sequence[PrecomputedEpoch]) -> dict[str, float]:
    """Compute aggregate Tier 1 local detector Precision, Recall, F1, and FPR."""
    tp = fp = fn = tn = 0
    for ep in precomputed_stream:
        for org_ep in ep.orgs.values():
            yt = org_ep.y_true
            yp = org_ep.alerts
            tp += int(np.sum(yt & yp))
            fp += int(np.sum((~yt) & yp))
            fn += int(np.sum(yt & (~yp)))
            tn += int(np.sum((~yt) & (~yp)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "local_precision": float(precision),
        "local_recall": float(recall),
        "local_f1": float(f1),
        "local_fpr": float(fpr),
        "local_tp": float(tp),
        "local_fp": float(fp),
        "local_fn": float(fn),
        "local_tn": float(tn),
    }


def _build_epoch_payloads(
    epoch: PrecomputedEpoch,
    baseline: str,
    dp_mechanism: DPMechanism | None,
    rng: np.random.Generator,
) -> dict[str, DPRelease | np.ndarray]:
    """Construct per-org payloads for a single baseline and epoch."""
    payloads: dict[str, DPRelease | np.ndarray] = {}
    for org_id, org_ep in epoch.orgs.items():
        if baseline == "local_only":
            payloads[org_id] = np.empty(0, dtype=np.float64)
        elif baseline == "binary":
            assert dp_mechanism is not None
            payloads[org_id] = dp_mechanism.release_binary_epoch(org_ep.alerts, rng=rng)
        elif baseline == "calibrated_score":
            assert dp_mechanism is not None
            payloads[org_id] = dp_mechanism.release_score_epoch(
                org_ep.alerts, org_ep.calibrated_scores, rng=rng
            )
        else:
            assert dp_mechanism is not None
            payloads[org_id] = dp_mechanism.release_epoch(
                org_ep.alerts, org_ep.profiles, rng=rng
            )
    return payloads


def evaluate_single_run(
    precomputed_stream: Sequence[PrecomputedEpoch],
    val_profile_epochs: Sequence[dict[str, np.ndarray]],
    val_score_epochs: Sequence[dict[str, np.ndarray]],
    baseline: str,
    epsilon: float,
    k: int,
    seed: int,
    m_min: float = DEFAULT_M_MIN,
    delta: float = DEFAULT_DELTA,
    calibration_quantile: float = DEFAULT_CALIBRATION_QUANTILE,
    tier1_metrics: dict[str, float] | None = None,
    tau_sim: float | None = None,
) -> dict[str, Any]:
    """Evaluate one (baseline, epsilon, k, seed[, tau_sim]) configuration across all 4 scenarios."""
    if baseline not in BASELINE_NAMES:
        raise ValueError(f"Unsupported baseline: {baseline!r}")

    eff_epsilon = float("inf") if baseline in ("local_only", "profile_nondp") else float(epsilon)
    if baseline == "local_only":
        dp_mech: DPMechanism | None = None
    elif baseline == "binary":
        dp_mech = DPMechanism(epsilon=eff_epsilon, delta=delta, sensitivity=1.0, seed=seed)
    else:
        dp_mech = DPMechanism(
            epsilon=eff_epsilon, delta=delta, sensitivity=SENSITIVITY_L2, seed=seed
        )

    coordinator = CentralCoordinator(
        baseline=baseline,
        k=k,
        m_min=m_min,
        threshold=tau_sim,
        calibration_quantile=calibration_quantile,
    )
    # Only auto-calibrate from benign val epochs when an explicit tau_sim override is absent.
    if tau_sim is None:
        if baseline == "calibrated_score" and dp_mech is not None:
            coordinator.calibrate_from_raw_benign(
                val_score_epochs, dp_mechanism=dp_mech, n_repeats=50, seed=seed + 1000
            )
        elif baseline in ("profile_nondp", "dp_profile") and dp_mech is not None:
            coordinator.calibrate_from_raw_benign(
                val_profile_epochs, dp_mechanism=dp_mech, n_repeats=50, seed=seed + 1000
            )

    rng = np.random.default_rng(seed + 2000)
    decisions_by_scenario: dict[str, list[CoordinationDecision]] = {s: [] for s in SCENARIO_NAMES}
    local_alerts_total = 0
    bytes_total = 0
    corroborated_orgs_total = 0

    for epoch in precomputed_stream:
        payloads = _build_epoch_payloads(epoch, baseline=baseline, dp_mechanism=dp_mech, rng=rng)
        decision = coordinator.evaluate_epoch(payloads)
        decisions_by_scenario[epoch.scenario].append(decision)
        local_alerts_total += sum(org_ep.raw_alert_count for org_ep in epoch.orgs.values())
        bytes_total += decision.bytes_received
        corroborated_orgs_total += len(decision.corroborated_orgs)

    def _rate(decs: Sequence[CoordinationDecision]) -> float:
        return float(sum(1 for d in decs if d.corroborated) / len(decs)) if decs else 0.0

    fer_a = _rate(decisions_by_scenario["A_benign_drift"])
    recall_b = _rate(decisions_by_scenario["B_shared_attack"])
    collision_c = _rate(decisions_by_scenario["C_concurrent_unrelated"])
    recall_d = _rate(decisions_by_scenario["D_unseen_holdout"])
    bd_decs = decisions_by_scenario["B_shared_attack"] + decisions_by_scenario["D_unseen_holdout"]
    coord_recall_bd = _rate(bd_decs)

    n_epochs = max(1, len(precomputed_stream))
    bytes_per_epoch = float(bytes_total / n_epochs)
    mean_local_alerts = float(local_alerts_total / n_epochs)
    alert_amplification = (
        float(corroborated_orgs_total / local_alerts_total) if local_alerts_total > 0 else 0.0
    )

    t1 = tier1_metrics if tier1_metrics is not None else compute_tier1_metrics(precomputed_stream)

    return {
        "seed": int(seed),
        "baseline": baseline,
        "epsilon": "inf" if math.isinf(eff_epsilon) else float(eff_epsilon),
        "k": int(k),
        "m_min": float(m_min),
        "threshold": None if coordinator.threshold is None else float(coordinator.threshold),
        "sigma": 0.0 if dp_mech is None else float(dp_mech.sigma),
        **t1,
        "coordinated_attack_recall": coord_recall_bd,
        "recall_B_shared": recall_b,
        "recall_D_holdout": recall_d,
        "fer_A_benign_drift": fer_a,
        "collision_rate_C_unrelated": collision_c,
        "alert_amplification": alert_amplification,
        "mean_local_alerts_per_epoch": mean_local_alerts,
        "bytes_per_epoch": bytes_per_epoch,
    }


def run_benchmark_suite(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    epsilons: Sequence[float] = SUPPORTED_EPSILONS,
    k_values: Sequence[int] = (2, 3),
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    target_fpr: float = 0.015,
    m_min: float = DEFAULT_M_MIN,
    sample_path: str | None = None,
    detector_map: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Run multi-seed Phase 2 benchmark across all baselines, epsilons, and k values."""
    df = load_sample_dataset(sample_path)
    dataset = partition_benign_non_iid(df=df, seed=42, use_cache=True)
    detectors, profilers = fit_org_models(
        dataset, target_fpr=target_fpr, random_state=42, detector_map=detector_map
    )
    val_prof_epochs, val_score_epochs = build_benign_val_epochs(
        dataset, detectors, profilers, epoch_size=epoch_size
    )

    raw_runs: list[dict[str, Any]] = []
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

        for k in k_values:
            for non_dp_baseline in ("local_only", "profile_nondp"):
                raw_runs.append(
                    evaluate_single_run(
                        precomputed, val_prof_epochs, val_score_epochs,
                        baseline=non_dp_baseline, epsilon=float("inf"), k=k, seed=seed,
                        m_min=m_min, tier1_metrics=tier1,
                    )
                )

            for eps in epsilons:
                for baseline in ("binary", "calibrated_score", "dp_profile"):
                    raw_runs.append(
                        evaluate_single_run(
                            precomputed, val_prof_epochs, val_score_epochs,
                            baseline=baseline, epsilon=eps, k=k, seed=seed,
                            m_min=m_min, tier1_metrics=tier1,
                        )
                    )

    df_runs = pd.DataFrame(raw_runs)
    metric_cols = [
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
        "mean_local_alerts_per_epoch",
        "bytes_per_epoch",
    ]
    agg_spec: dict[str, list[str]] = {col: ["mean", "std"] for col in metric_cols}
    summary_df = (
        df_runs.groupby(["baseline", "epsilon", "k"], sort=False)
        .agg(agg_spec)
        .reset_index()
    )
    summary_df.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary_df.columns.to_flat_index()
    ]
    return raw_runs, summary_df
