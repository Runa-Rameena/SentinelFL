"""Run multi-seed Phase 2 SentinelFL benchmark experiments and save summary artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentinelfl.coordinator import BASELINE_NAMES, DEFAULT_M_MIN  # noqa: E402
from sentinelfl.dp import DEFAULT_DELTA, SUPPORTED_EPSILONS  # noqa: E402
from sentinelfl.evaluate import run_benchmark_suite  # noqa: E402
from sentinelfl.partitioning import ORG_DETECTORS, SCENARIO_NAMES  # noqa: E402


def main() -> None:
    seeds = (42, 43, 44, 45, 46)
    k_values = (2, 3)
    epoch_size = 200
    epochs_per_scenario = 4
    attack_fraction = 0.35
    target_fpr = 0.015
    m_min = DEFAULT_M_MIN

    raw_runs, summary_df = run_benchmark_suite(
        seeds=seeds,
        epsilons=SUPPORTED_EPSILONS,
        k_values=k_values,
        epoch_size=epoch_size,
        epochs_per_scenario=epochs_per_scenario,
        attack_fraction=attack_fraction,
        target_fpr=target_fpr,
        m_min=m_min,
    )

    # Verify Tier 1 invariance across baselines within each seed
    by_seed: dict[int, list[dict]] = {}
    for row in raw_runs:
        by_seed.setdefault(row["seed"], []).append(row)
    for seed, rows in by_seed.items():
        f1_vals = [r["local_f1"] for r in rows]
        if not np.allclose(f1_vals, f1_vals[0], atol=1e-12):
            raise AssertionError(f"Tier 1 local_f1 varied across baselines for seed={seed}")

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "baseline_comparison.csv"
    summary_df.to_csv(csv_path, index=False)

    summary_payload = {
        "config": {
            "seeds": list(seeds),
            "baselines": list(BASELINE_NAMES),
            "scenarios": list(SCENARIO_NAMES),
            "org_detectors": dict(ORG_DETECTORS),
            "epsilons": ["inf" if e == float("inf") else float(e) for e in SUPPORTED_EPSILONS],
            "k_values": list(k_values),
            "epoch_size": epoch_size,
            "epochs_per_scenario": epochs_per_scenario,
            "attack_fraction": attack_fraction,
            "target_fpr": target_fpr,
            "m_min": m_min,
            "delta": DEFAULT_DELTA,
            "tier1_invariant_across_baselines": True,
        },
        "summary": summary_df.to_dict(orient="records"),
        "raw_runs": raw_runs,
    }
    json_path = results_dir / "experiment_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Saved {csv_path} ({len(summary_df)} rows)")
    print(f"Saved {json_path} ({len(raw_runs)} raw runs)")
    cols = [
        "baseline",
        "epsilon",
        "k",
        "local_f1_mean",
        "coordinated_attack_recall_mean",
        "recall_B_shared_mean",
        "recall_D_holdout_mean",
        "fer_A_benign_drift_mean",
        "collision_rate_C_unrelated_mean",
        "bytes_per_epoch_mean",
    ]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
