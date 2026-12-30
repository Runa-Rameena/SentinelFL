"""Run all 4 panel-requested multi-seed SentinelFL ablations and save CSV/JSON artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentinelfl.layer6_evaluation import run_all_ablations  # noqa: E402


def main() -> None:
    payload, combined_df = run_all_ablations()

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "ablation_comparison.csv"
    combined_df.to_csv(csv_path, index=False)

    json_path = results_dir / "ablation_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {csv_path} ({len(combined_df)} summary rows)")
    print(f"Saved {json_path}")

    display_cols = [
        "ablation",
        "variant",
        "epsilon",
        "k",
        "local_f1_mean",
        "coordinated_attack_recall_mean",
        "recall_B_shared_mean",
        "recall_D_holdout_mean",
        "fer_A_benign_drift_mean",
        "collision_rate_C_unrelated_mean",
    ]
    print(combined_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
