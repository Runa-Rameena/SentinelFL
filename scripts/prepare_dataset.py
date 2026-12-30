"""Stream CICIoT2023 MERGED_CSV files to audit the dataset and build a ~400k stratified sample.

Memory-safe for 8 GB laptops: processes one chunk at a time in float32 and never
loads the full 8.66 GB dataset into RAM.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentinelfl.features import LABEL_COLUMN, RAW_FEATURE_NAMES  # noqa: E402

DATASET_DIR = PROJECT_ROOT / "CIC_IOT_Dataset2023" / "MERGED_CSV"
DATA_DIR = PROJECT_ROOT / "data"
AUDIT_PATH = DATA_DIR / "dataset_audit.json"
SAMPLE_CSV_GZ_PATH = DATA_DIR / "ciciot2023_sample.csv.gz"
SAMPLE_PARQUET_PATH = DATA_DIR / "ciciot2023_sample.parquet"

CHUNK_SIZE = 250_000
TARGET_TOTAL_ROWS = 400_000
TARGET_BENIGN_ROWS = 135_000
RANDOM_SEED = 42


def _compute_stratified_quotas(
    label_counts: dict[str, int],
    target_total: int = TARGET_TOTAL_ROWS,
    target_benign: int = TARGET_BENIGN_ROWS,
) -> dict[str, int]:
    """Allocate ~135k rows to benign traffic and water-fill the rest across all attack classes."""
    quotas: dict[str, int] = {}
    benign_key = "BENIGN" if "BENIGN" in label_counts else "BenignTraffic"
    benign_avail = label_counts.get(benign_key, 0)
    benign_q = min(benign_avail, target_benign)
    if benign_q > 0:
        quotas[benign_key] = benign_q

    attack_budget = target_total - benign_q
    invalid_labels = {"<NA>", "nan", "None", ""}
    attack_labels = sorted(
        lbl for lbl in label_counts if lbl != benign_key and lbl not in invalid_labels
    )
    if not attack_labels:
        return quotas

    # Water-filling: rare attack classes keep 100% of their rows; common ones share equally.
    remaining_budget = attack_budget
    unfilled = list(attack_labels)
    while unfilled and remaining_budget > 0:
        cap = remaining_budget // len(unfilled)
        if cap == 0:
            # Distribute leftover 1-by-1 to the smallest remaining classes
            for lbl in unfilled[:remaining_budget]:
                quotas[lbl] = quotas.get(lbl, 0) + 1
            remaining_budget = 0
            break

        next_unfilled: list[str] = []
        spent = 0
        for lbl in unfilled:
            avail = label_counts[lbl] - quotas.get(lbl, 0)
            take = min(avail, cap)
            quotas[lbl] = quotas.get(lbl, 0) + take
            spent += take
            if quotas[lbl] < label_counts[lbl]:
                next_unfilled.append(lbl)

        remaining_budget -= spent
        if spent == 0:
            break
        unfilled = next_unfilled

    return quotas


def pass1_audit(csv_files: list[Path]) -> dict:
    """Stream all CSV files to collect exact label counts and inf/NaN statistics."""
    dtype_map = {col: np.float32 for col in RAW_FEATURE_NAMES}
    dtype_map[LABEL_COLUMN] = "string"

    label_counts: Counter[str] = Counter()
    nan_counts = np.zeros(len(RAW_FEATURE_NAMES), dtype=np.int64)
    posinf_counts = np.zeros(len(RAW_FEATURE_NAMES), dtype=np.int64)
    neginf_counts = np.zeros(len(RAW_FEATURE_NAMES), dtype=np.int64)
    total_rows = 0
    rows_with_any_nonfinite = 0
    per_file_rows: dict[str, int] = {}

    t0 = time.time()
    for idx, path in enumerate(csv_files, start=1):
        file_rows = 0
        for chunk in pd.read_csv(
            path,
            usecols=list(RAW_FEATURE_NAMES) + [LABEL_COLUMN],
            dtype=dtype_map,
            chunksize=CHUNK_SIZE,
        ):
            n = len(chunk)
            file_rows += n
            total_rows += n

            vc = chunk[LABEL_COLUMN].value_counts(dropna=False)
            for lbl, cnt in vc.items():
                label_counts[str(lbl)] += int(cnt)

            arr = chunk.loc[:, list(RAW_FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=False)
            is_nan = np.isnan(arr)
            is_posinf = np.isposinf(arr)
            is_neginf = np.isneginf(arr)

            nan_counts += is_nan.sum(axis=0, dtype=np.int64)
            posinf_counts += is_posinf.sum(axis=0, dtype=np.int64)
            neginf_counts += is_neginf.sum(axis=0, dtype=np.int64)
            rows_with_any_nonfinite += int((is_nan | is_posinf | is_neginf).any(axis=1).sum())

        per_file_rows[path.name] = file_rows
        if idx % 10 == 0 or idx == len(csv_files):
            elapsed = time.time() - t0
            print(
                f"[Pass 1/2 Audit] {idx}/{len(csv_files)} files | "
                f"total_rows={total_rows:,} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    sorted_labels = dict(sorted(label_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    per_feature_nonfinite = {
        feat: {
            "nan": int(nan_counts[i]),
            "posinf": int(posinf_counts[i]),
            "neginf": int(neginf_counts[i]),
        }
        for i, feat in enumerate(RAW_FEATURE_NAMES)
        if nan_counts[i] or posinf_counts[i] or neginf_counts[i]
    }

    return {
        "num_files": len(csv_files),
        "total_rows": int(total_rows),
        "num_features": len(RAW_FEATURE_NAMES),
        "num_classes": len(sorted_labels),
        "rows_with_any_nonfinite": int(rows_with_any_nonfinite),
        "total_nan": int(nan_counts.sum()),
        "total_posinf": int(posinf_counts.sum()),
        "total_neginf": int(neginf_counts.sum()),
        "per_feature_nonfinite": per_feature_nonfinite,
        "label_counts": sorted_labels,
        "per_file_rows": per_file_rows,
    }


def pass2_sample(
    csv_files: list[Path],
    label_counts: dict[str, int],
    quotas: dict[str, int],
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Stream CSV files and extract exact uniformly sampled rows per label."""
    rng = np.random.default_rng(seed)
    selected_positions: dict[str, np.ndarray] = {}
    for lbl, q in quotas.items():
        total = label_counts[lbl]
        if q >= total:
            selected_positions[lbl] = np.arange(total, dtype=np.int64)
        else:
            pos = rng.choice(total, size=q, replace=False)
            pos.sort()
            selected_positions[lbl] = pos.astype(np.int64)

    seen_counts: dict[str, int] = {lbl: 0 for lbl in quotas}
    cursors: dict[str, int] = {lbl: 0 for lbl in quotas}
    sampled_chunks: list[pd.DataFrame] = []

    dtype_map = {col: np.float32 for col in RAW_FEATURE_NAMES}
    dtype_map[LABEL_COLUMN] = "string"

    t0 = time.time()
    for idx, path in enumerate(csv_files, start=1):
        for chunk in pd.read_csv(
            path,
            usecols=list(RAW_FEATURE_NAMES) + [LABEL_COLUMN],
            dtype=dtype_map,
            chunksize=CHUNK_SIZE,
        ):
            labels_arr = chunk[LABEL_COLUMN].fillna("<NA>").astype(str).to_numpy()
            keep_indices: list[np.ndarray] = []

            for lbl in np.unique(labels_arr):
                if lbl not in quotas or quotas[lbl] == 0:
                    continue
                sel = selected_positions[lbl]
                cur = cursors[lbl]
                if cur >= len(sel):
                    continue

                mask_idx = np.flatnonzero(labels_arr == lbl)
                start_global = seen_counts[lbl]
                end_global = start_global + len(mask_idx)
                seen_counts[lbl] = end_global

                # Find slice of sorted `sel` falling in [start_global, end_global)
                right = int(np.searchsorted(sel, end_global, side="left"))
                if right > cur:
                    local_offsets = sel[cur:right] - start_global
                    keep_indices.append(mask_idx[local_offsets])
                    cursors[lbl] = right

            if keep_indices:
                take_idx = np.concatenate(keep_indices)
                take_idx.sort()
                sub = chunk.iloc[take_idx].copy()
                # Sanitize non-finite values in the saved clean sample
                feat_vals = sub.loc[:, list(RAW_FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=True)
                np.nan_to_num(feat_vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                sub.loc[:, list(RAW_FEATURE_NAMES)] = feat_vals
                sampled_chunks.append(sub)

        if idx % 10 == 0 or idx == len(csv_files):
            collected = sum(len(c) for c in sampled_chunks)
            elapsed = time.time() - t0
            print(
                f"[Pass 2/2 Sample] {idx}/{len(csv_files)} files | "
                f"collected={collected:,} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    df_sample = pd.concat(sampled_chunks, ignore_index=True)
    # Shuffle deterministically so sample order is not file-clustered
    df_sample = df_sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_sample


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATASET_DIR}")

    print(f"Found {len(csv_files)} CSV files in {DATASET_DIR}", flush=True)
    if AUDIT_PATH.exists() and "--force-audit" not in sys.argv:
        print(f"Reusing existing audit from {AUDIT_PATH}", flush=True)
        with open(AUDIT_PATH, "r", encoding="utf-8") as f:
            audit = json.load(f)
    else:
        audit = pass1_audit(csv_files)

    quotas = _compute_stratified_quotas(audit["label_counts"])
    audit["sample_quotas"] = quotas
    audit["sample_target_rows"] = int(sum(quotas.values()))

    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"Wrote dataset audit to {AUDIT_PATH}", flush=True)

    df_sample = pass2_sample(csv_files, audit["label_counts"], quotas, seed=RANDOM_SEED)

    try:
        import pyarrow  # noqa: F401

        df_sample.to_parquet(SAMPLE_PARQUET_PATH, index=False)
        out_path = SAMPLE_PARQUET_PATH
    except ImportError:
        df_sample.to_csv(SAMPLE_CSV_GZ_PATH, index=False, compression="gzip")
        out_path = SAMPLE_CSV_GZ_PATH

    print(
        f"Saved {len(df_sample):,} stratified rows ({df_sample[LABEL_COLUMN].nunique()} classes) "
        f"to {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
