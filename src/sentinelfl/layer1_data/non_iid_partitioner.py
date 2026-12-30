"""Layer 1 (Non-IID Partitioner): 5-organisation K-Means benign clustering and disjointness verification.

What it does:
    Loads the CICIoT2023 stratified sample, clusters BENIGN traffic into 5
    non-IID IoT organisations (`org_1`..`org_5`) via K-Means, splits each org's
    benign rows into disjoint `train`/`val`/`test` partitions, caches the
    deterministic split artifact, and verifies zero row overlap and benign-only
    `train`/`val` integrity.

Why it exists:
    Real-world IoT networks exhibit heterogeneous baseline traffic profiles
    (non-IID). Partitioning benign traffic into distinct clusters simulates
    realistic federated heterogeneity while guaranteeing zero data leakage
    between organisations and splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from sentinelfl.layer1_data.preprocessing import FeaturePreprocessor, clean_features
from sentinelfl.layer1_data.schema import (
    FEATURE_GROUPS,
    LABEL_COLUMN,
    RAW_FEATURE_NAMES,
)

ORG_IDS: tuple[str, ...] = ("org_1", "org_2", "org_3", "org_4", "org_5")

ORG_DETECTORS: dict[str, str] = {
    "org_1": "isolation_forest",
    "org_2": "isolation_forest",
    "org_3": "isolation_forest",
    "org_4": "pca_spe",
    "org_5": "pca_spe",
}

BENIGN_LABEL: str = "BENIGN"

DEFAULT_SAMPLE_PARQUET = Path("data/ciciot2023_sample.parquet")
DEFAULT_SAMPLE_CSV_GZ = Path("data/ciciot2023_sample.csv.gz")
DEFAULT_PARTITION_ARTIFACT = Path("data/ciciot2023_partitions.npz")


def resolve_sample_path(sample_path: str | Path | None = None) -> Path:
    """Locate the stratified CICIoT2023 sample file."""
    if sample_path is not None:
        path = Path(sample_path)
        if not path.exists():
            raise FileNotFoundError(f"Sample dataset not found: {path}")
        return path

    if DEFAULT_SAMPLE_PARQUET.exists():
        return DEFAULT_SAMPLE_PARQUET
    if DEFAULT_SAMPLE_CSV_GZ.exists():
        return DEFAULT_SAMPLE_CSV_GZ
    raise FileNotFoundError(
        f"Neither {DEFAULT_SAMPLE_PARQUET} nor {DEFAULT_SAMPLE_CSV_GZ} exists."
    )


def load_sample_dataset(sample_path: str | Path | None = None) -> pd.DataFrame:
    """Load the stratified CICIoT2023 sample with float32 features and RangeIndex."""
    path = resolve_sample_path(sample_path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        dtype_map = {col: np.float32 for col in RAW_FEATURE_NAMES}
        df = pd.read_csv(path, dtype=dtype_map)

    expected_cols = set(RAW_FEATURE_NAMES) | {LABEL_COLUMN}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df = df.reset_index(drop=True)
    return df


@dataclass
class PartitionedDataset:
    """Container for the 5-org non-IID benign splits and full sample dataframe."""

    df: pd.DataFrame
    org_splits: dict[str, dict[str, np.ndarray]]
    org_profiles: dict[str, dict[str, float]]
    seed: int

    def get_org_split(self, org_id: str, split: str) -> pd.DataFrame:
        """Return the DataFrame slice for a given org and split ('train'|'val'|'test')."""
        if org_id not in self.org_splits:
            raise KeyError(f"Unknown org_id: {org_id!r}")
        if split not in self.org_splits[org_id]:
            raise KeyError(f"Unknown split {split!r} for {org_id!r}")
        return self.df.iloc[self.org_splits[org_id][split]]

    def get_org_features(self, org_id: str, split: str, apply_log1p: bool = False) -> np.ndarray:
        """Return cleaned float32 feature matrix for a given org and split."""
        sub = self.get_org_split(org_id, split)
        return clean_features(sub, apply_log1p=apply_log1p)

    def verify_disjointness(self) -> None:
        """Verify zero row overlap across all orgs/splits and benign-only train/val."""
        verify_disjointness(self)


def verify_disjointness(dataset: PartitionedDataset) -> None:
    """Verify zero row overlap across all orgs/splits and benign-only train/val."""
    seen: set[int] = set()
    labels = dataset.df[LABEL_COLUMN].to_numpy()
    for org_id in ORG_IDS:
        for split in ("train", "val", "test"):
            idx = dataset.org_splits[org_id][split]
            idx_list = idx.tolist()
            if len(idx_list) != len(set(idx_list)):
                raise AssertionError(f"Duplicate row indices within {org_id}/{split}")
            overlap = seen.intersection(idx_list)
            if overlap:
                raise AssertionError(
                    f"Row index overlap detected in {org_id}/{split}: {len(overlap)} rows"
                )
            seen.update(idx_list)
            if split in ("train", "val"):
                split_labels = labels[idx]
                if not np.all(split_labels == BENIGN_LABEL):
                    bad = np.unique(split_labels[split_labels != BENIGN_LABEL]).tolist()
                    raise AssertionError(
                        f"Non-benign labels leaked into {org_id}/{split}: {bad}"
                    )


def _compute_org_profiles(
    df: pd.DataFrame,
    org_splits: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, float]]:
    """Compute interpretable traffic-profile summaries per org on benign train rows."""
    key_cols = ("Rate", "AVG", "IAT", "TCP", "UDP", "HTTPS", "DNS", "Number")
    profiles: dict[str, dict[str, float]] = {}
    for org_id in ORG_IDS:
        train_idx = org_splits[org_id]["train"]
        sub = df.iloc[train_idx]
        prof: dict[str, float] = {
            "train_rows": float(len(train_idx)),
            "val_rows": float(len(org_splits[org_id]["val"])),
            "test_rows": float(len(org_splits[org_id]["test"])),
        }
        for col in key_cols:
            prof[f"mean_{col}"] = float(sub[col].mean())
        for group_name, cols in FEATURE_GROUPS.items():
            prof[f"group_norm_{group_name}"] = float(
                np.linalg.norm(sub.loc[:, list(cols)].mean(axis=0).to_numpy(dtype=np.float64))
            )
        profiles[org_id] = prof
    return profiles


def _save_partition_artifact(
    artifact_path: Path,
    org_splits: dict[str, dict[str, np.ndarray]],
    seed: int,
    n_rows: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
) -> None:
    """Persist deterministic org split indices to a compressed .npz artifact."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "meta_seed": np.array([seed], dtype=np.int64),
        "meta_n_rows": np.array([n_rows], dtype=np.int64),
        "meta_fracs": np.array([train_frac, val_frac, test_frac], dtype=np.float64),
    }
    for org_id in ORG_IDS:
        for split in ("train", "val", "test"):
            payload[f"{org_id}__{split}"] = org_splits[org_id][split].astype(np.int64)
    np.savez_compressed(artifact_path, **payload)


def _load_partition_artifact(
    artifact_path: Path,
    seed: int,
    n_rows: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
) -> dict[str, dict[str, np.ndarray]] | None:
    """Load cached org split indices if metadata matches; otherwise return None."""
    if not artifact_path.exists():
        return None
    try:
        with np.load(artifact_path) as data:
            if int(data["meta_seed"][0]) != seed or int(data["meta_n_rows"][0]) != n_rows:
                return None
            fracs = data["meta_fracs"]
            if not np.allclose(fracs, [train_frac, val_frac, test_frac], atol=1e-9):
                return None
            org_splits: dict[str, dict[str, np.ndarray]] = {}
            for org_id in ORG_IDS:
                org_splits[org_id] = {
                    split: data[f"{org_id}__{split}"].astype(np.int64)
                    for split in ("train", "val", "test")
                }
            return org_splits
    except (KeyError, ValueError, OSError):
        return None


def partition_benign_non_iid(
    df: pd.DataFrame | None = None,
    seed: int = 42,
    train_frac: float = 0.50,
    val_frac: float = 0.20,
    test_frac: float = 0.30,
    sample_path: str | Path | None = None,
    artifact_path: str | Path | None = DEFAULT_PARTITION_ARTIFACT,
    use_cache: bool = True,
) -> PartitionedDataset:
    """Cluster BENIGN traffic into 5 non-IID IoT orgs with disjoint train/val/test splits."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    if df is None:
        df = load_sample_dataset(sample_path)
    else:
        df = df.reset_index(drop=True)

    art_path = Path(artifact_path) if artifact_path is not None else None
    org_splits: dict[str, dict[str, np.ndarray]] | None = None
    if use_cache and art_path is not None:
        org_splits = _load_partition_artifact(
            art_path, seed=seed, n_rows=len(df),
            train_frac=train_frac, val_frac=val_frac, test_frac=test_frac,
        )

    if org_splits is None:
        benign_idx = np.flatnonzero(df[LABEL_COLUMN].to_numpy() == BENIGN_LABEL).astype(np.int64)
        if len(benign_idx) < len(ORG_IDS) * 100:
            raise ValueError(f"Insufficient benign rows ({len(benign_idx)}) for 5 orgs")

        X_benign = FeaturePreprocessor().fit_transform(df.iloc[benign_idx])
        km = KMeans(n_clusters=len(ORG_IDS), random_state=seed, n_init=10)
        cluster_ids = km.fit_predict(X_benign)

        # Deterministic ordering of clusters by size descending so org_1..org_5 are stable.
        counts = np.bincount(cluster_ids, minlength=len(ORG_IDS))
        ordered_clusters = np.argsort(-counts, kind="stable")

        org_splits = {}
        for org_pos, cluster_id in enumerate(ordered_clusters):
            org_id = ORG_IDS[org_pos]
            members = benign_idx[cluster_ids == cluster_id].copy()
            rng = np.random.default_rng(seed + org_pos + 1)
            rng.shuffle(members)

            n = len(members)
            n_train = int(np.floor(n * train_frac))
            n_val = int(np.floor(n * val_frac))
            train_idx = np.sort(members[:n_train])
            val_idx = np.sort(members[n_train : n_train + n_val])
            test_idx = np.sort(members[n_train + n_val :])

            org_splits[org_id] = {
                "train": train_idx,
                "val": val_idx,
                "test": test_idx,
            }

        if art_path is not None:
            _save_partition_artifact(
                art_path,
                org_splits=org_splits,
                seed=seed,
                n_rows=len(df),
                train_frac=train_frac,
                val_frac=val_frac,
                test_frac=test_frac,
            )

    profiles = _compute_org_profiles(df, org_splits)
    dataset = PartitionedDataset(df=df, org_splits=org_splits, org_profiles=profiles, seed=seed)
    dataset.verify_disjointness()
    return dataset
