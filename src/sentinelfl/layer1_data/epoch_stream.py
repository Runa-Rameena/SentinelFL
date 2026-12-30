"""Layer 1 (Epoch Stream): Synchronized disjoint multi-organisation epoch stream builder.

What it does:
    Constructs deterministic, strictly disjoint `SynchronizedEpoch` streams
    across 4 evaluation scenarios (`A_benign_drift`, `B_shared_attack`,
    `C_concurrent_unrelated`, `D_unseen_holdout`) using `_DisjointPoolCursor`.

Why it exists:
    Enables parallel-composition Differential Privacy accounting (every flow
    appears in at most one epoch) and tests both coordinated-attack recall
    (Scenarios B, D) and false-corroboration rejection under benign drift (A)
    and concurrent unrelated attacks (C).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sentinelfl.layer1_data.non_iid_partitioner import (
    BENIGN_LABEL,
    DEFAULT_PARTITION_ARTIFACT,
    ORG_DETECTORS,
    ORG_IDS,
    PartitionedDataset,
    partition_benign_non_iid,
)
from sentinelfl.layer1_data.schema import LABEL_COLUMN, RAW_FEATURE_NAMES

SCENARIO_NAMES: tuple[str, ...] = (
    "A_benign_drift",
    "B_shared_attack",
    "C_concurrent_unrelated",
    "D_unseen_holdout",
)

ATTACK_FAMILIES: dict[str, tuple[str, ...]] = {
    "DDOS": (
        "DDOS-ICMP_FLOOD",
        "DDOS-UDP_FLOOD",
        "DDOS-TCP_FLOOD",
        "DDOS-PSHACK_FLOOD",
        "DDOS-SYN_FLOOD",
        "DDOS-RSTFINFLOOD",
        "DDOS-SYNONYMOUSIP_FLOOD",
        "DDOS-ICMP_FRAGMENTATION",
        "DDOS-UDP_FRAGMENTATION",
        "DDOS-ACK_FRAGMENTATION",
        "DDOS-HTTP_FLOOD",
    ),
    "DOS": (
        "DOS-UDP_FLOOD",
        "DOS-TCP_FLOOD",
        "DOS-SYN_FLOOD",
        "DOS-HTTP_FLOOD",
    ),
    "MIRAI": (
        "MIRAI-GREETH_FLOOD",
        "MIRAI-UDPPLAIN",
        "MIRAI-GREIP_FLOOD",
    ),
    "RECON": (
        "RECON-HOSTDISCOVERY",
        "RECON-OSSCAN",
        "RECON-PORTSCAN",
        "VULNERABILITYSCAN",
        "RECON-PINGSWEEP",
    ),
    "SPOOFING": (
        "MITM-ARPSPOOFING",
        "DNS_SPOOFING",
    ),
    "HOLDOUT": (
        "DDOS-SLOWLORIS",
        "DICTIONARYBRUTEFORCE",
        "BROWSERHIJACKING",
        "COMMANDINJECTION",
        "SQLINJECTION",
        "XSS",
        "BACKDOOR_MALWARE",
        "UPLOADING_ATTACK",
    ),
}

HOLDOUT_ATTACK_CLASSES: tuple[str, ...] = ATTACK_FAMILIES["HOLDOUT"]


@dataclass
class OrgEpoch:
    """Single organisation's synchronized window of W flow records."""

    epoch_id: int
    scenario: str
    org_id: str
    detector_type: str
    row_indices: np.ndarray
    X: np.ndarray
    labels: np.ndarray
    is_attack: bool
    attack_category: str | None
    attack_family: str | None
    attack_fraction: float


@dataclass
class SynchronizedEpoch:
    """Synchronized multi-org epoch across all 5 organisations."""

    epoch_id: int
    scenario: str
    orgs: dict[str, OrgEpoch]
    ground_truth_coordinated: bool
    description: str


EpochScenario = SynchronizedEpoch


class _DisjointPoolCursor:
    """Draws strictly disjoint row indices from per-org benign test & per-class attack pools."""

    def __init__(self, df: pd.DataFrame, org_splits: dict[str, dict[str, np.ndarray]], seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.benign_pools: dict[str, np.ndarray] = {}
        self.benign_pos: dict[str, int] = {}

        # Order benign test pool by Rate quantile-noisy sort so sequential draws exhibit gentle drift.
        rate_vals = df["Rate"].to_numpy(dtype=np.float64)
        for org_id in ORG_IDS:
            pool = org_splits[org_id]["test"].copy()
            noise = self.rng.normal(0.0, 0.25, size=len(pool))
            ranks = np.argsort(np.log1p(np.maximum(rate_vals[pool], 0.0)) + noise, kind="stable")
            self.benign_pools[org_id] = pool[ranks]
            self.benign_pos[org_id] = 0

        labels = df[LABEL_COLUMN].to_numpy()
        self.attack_pools: dict[str, np.ndarray] = {}
        self.attack_pos: dict[str, int] = {}
        for cls_name in np.unique(labels):
            if cls_name == BENIGN_LABEL:
                continue
            cls_idx = np.flatnonzero(labels == cls_name).astype(np.int64)
            self.rng.shuffle(cls_idx)
            self.attack_pools[str(cls_name)] = cls_idx
            self.attack_pos[str(cls_name)] = 0

    def draw_benign(self, org_id: str, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        pos = self.benign_pos[org_id]
        pool = self.benign_pools[org_id]
        if pos + count > len(pool):
            raise ValueError(
                f"Exhausted disjoint benign test pool for {org_id}: "
                f"requested {count}, remaining {len(pool) - pos}"
            )
        self.benign_pos[org_id] = pos + count
        return pool[pos : pos + count]

    def draw_attack(self, attack_class: str, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        if attack_class not in self.attack_pools:
            raise KeyError(f"Attack class not found in sample: {attack_class!r}")
        pos = self.attack_pos[attack_class]
        pool = self.attack_pools[attack_class]
        if pos + count > len(pool):
            raise ValueError(
                f"Exhausted disjoint attack pool for {attack_class!r}: "
                f"requested {count}, remaining {len(pool) - pos}"
            )
        self.attack_pos[attack_class] = pos + count
        return pool[pos : pos + count]


def _make_org_epoch(
    X_all: np.ndarray,
    labels_all: np.ndarray,
    epoch_id: int,
    scenario: str,
    org_id: str,
    row_indices: np.ndarray,
    attack_category: str | None,
    attack_family: str | None,
    attack_fraction: float,
    rng: np.random.Generator,
) -> OrgEpoch:
    perm = rng.permutation(len(row_indices))
    shuffled_idx = row_indices[perm]
    return OrgEpoch(
        epoch_id=epoch_id,
        scenario=scenario,
        org_id=org_id,
        detector_type=ORG_DETECTORS[org_id],
        row_indices=shuffled_idx,
        X=X_all[shuffled_idx],
        labels=labels_all[shuffled_idx],
        is_attack=attack_category is not None,
        attack_category=attack_category,
        attack_family=attack_family,
        attack_fraction=float(attack_fraction),
    )


def build_epoch_stream(
    dataset: PartitionedDataset | None = None,
    seed: int = 42,
    epoch_size: int = 200,
    epochs_per_scenario: int = 4,
    attack_fraction: float = 0.35,
    sample_path: str | Path | None = None,
    artifact_path: str | Path | None = DEFAULT_PARTITION_ARTIFACT,
) -> list[SynchronizedEpoch]:
    """Build a deterministic, strictly disjoint synchronized epoch stream across 4 scenarios.

    Scenarios:
      - A_benign_drift: 100% BENIGN across all 5 orgs with gradual rate-quantile drift.
      - B_shared_attack: Same attack category hits >=3 orgs spanning IF and PCA detectors.
      - C_concurrent_unrelated: org_1..2 see DDOS while org_4..5 simultaneously see RECON/SPOOFING.
      - D_unseen_holdout: Holdout zero-day attack categories hit >=3 orgs spanning IF and PCA.
    """
    if epoch_size <= 0:
        raise ValueError("epoch_size must be positive")
    if epochs_per_scenario <= 0:
        raise ValueError("epochs_per_scenario must be positive")
    if not (0.0 < attack_fraction <= 1.0):
        raise ValueError("attack_fraction must be in (0, 1]")

    if dataset is None:
        dataset = partition_benign_non_iid(
            seed=seed,
            sample_path=sample_path,
            artifact_path=artifact_path,
            use_cache=True,
        )

    df = dataset.df
    X_all = df.loc[:, list(RAW_FEATURE_NAMES)].to_numpy(dtype=np.float32, copy=False)
    labels_all = df[LABEL_COLUMN].to_numpy()
    cursor = _DisjointPoolCursor(df, dataset.org_splits, seed=seed + 100)
    rng = np.random.default_rng(seed + 200)

    n_attack = max(1, int(round(epoch_size * attack_fraction)))
    n_benign_mix = epoch_size - n_attack

    shared_attacks = [
        ("DDOS-ICMP_FLOOD", "DDOS"),
        ("MIRAI-UDPPLAIN", "MIRAI"),
        ("DOS-SYN_FLOOD", "DOS"),
        ("DDOS-TCP_FLOOD", "DDOS"),
    ]
    concurrent_pairs = [
        (("DDOS-ICMP_FLOOD", "DDOS"), ("RECON-OSSCAN", "RECON")),
        (("DDOS-UDP_FLOOD", "DDOS"), ("MITM-ARPSPOOFING", "SPOOFING")),
        (("DDOS-TCP_FLOOD", "DDOS"), ("DNS_SPOOFING", "SPOOFING")),
        (("DDOS-SYN_FLOOD", "DDOS"), ("RECON-PORTSCAN", "RECON")),
    ]
    holdout_attacks = [
        ("DDOS-SLOWLORIS", "HOLDOUT"),
        ("SQLINJECTION", "HOLDOUT"),
        ("BACKDOOR_MALWARE", "HOLDOUT"),
        ("COMMANDINJECTION", "HOLDOUT"),
    ]

    stream: list[SynchronizedEpoch] = []
    epoch_id = 0

    # Scenario A: Benign drift across all 5 orgs
    for _ in range(epochs_per_scenario):
        orgs: dict[str, OrgEpoch] = {}
        for org_id in ORG_IDS:
            idx = cursor.draw_benign(org_id, epoch_size)
            orgs[org_id] = _make_org_epoch(
                X_all, labels_all, epoch_id, "A_benign_drift", org_id,
                idx, None, None, 0.0, rng,
            )
        stream.append(
            SynchronizedEpoch(
                epoch_id=epoch_id,
                scenario="A_benign_drift",
                orgs=orgs,
                ground_truth_coordinated=False,
                description="All 5 orgs observe disjoint benign traffic with rate drift.",
            )
        )
        epoch_id += 1

    # Scenario B: Shared attack across >= 3 orgs including both IF (org_1..3) and PCA (org_4..5)
    b_org_sets = [
        ("org_1", "org_2", "org_4"),
        ("org_1", "org_3", "org_4", "org_5"),
        ("org_2", "org_3", "org_5"),
        ("org_1", "org_2", "org_4", "org_5"),
    ]
    for step in range(epochs_per_scenario):
        atk_cls, atk_fam = shared_attacks[step % len(shared_attacks)]
        attacked_orgs = set(b_org_sets[step % len(b_org_sets)])
        orgs = {}
        for org_id in ORG_IDS:
            if org_id in attacked_orgs:
                idx = np.concatenate([
                    cursor.draw_benign(org_id, n_benign_mix),
                    cursor.draw_attack(atk_cls, n_attack),
                ])
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "B_shared_attack", org_id,
                    idx, atk_cls, atk_fam, n_attack / epoch_size, rng,
                )
            else:
                idx = cursor.draw_benign(org_id, epoch_size)
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "B_shared_attack", org_id,
                    idx, None, None, 0.0, rng,
                )
        stream.append(
            SynchronizedEpoch(
                epoch_id=epoch_id,
                scenario="B_shared_attack",
                orgs=orgs,
                ground_truth_coordinated=True,
                description=f"Shared {atk_cls} across {sorted(attacked_orgs)}.",
            )
        )
        epoch_id += 1

    # Scenario C: Concurrent unrelated attacks (IF orgs see DDOS, PCA orgs see RECON/SPOOFING)
    for step in range(epochs_per_scenario):
        (ddos_cls, ddos_fam), (other_cls, other_fam) = concurrent_pairs[step % len(concurrent_pairs)]
        orgs = {}
        for org_id in ORG_IDS:
            if org_id in ("org_1", "org_2"):
                idx = np.concatenate([
                    cursor.draw_benign(org_id, n_benign_mix),
                    cursor.draw_attack(ddos_cls, n_attack),
                ])
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "C_concurrent_unrelated", org_id,
                    idx, ddos_cls, ddos_fam, n_attack / epoch_size, rng,
                )
            elif org_id in ("org_4", "org_5"):
                idx = np.concatenate([
                    cursor.draw_benign(org_id, n_benign_mix),
                    cursor.draw_attack(other_cls, n_attack),
                ])
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "C_concurrent_unrelated", org_id,
                    idx, other_cls, other_fam, n_attack / epoch_size, rng,
                )
            else:
                idx = cursor.draw_benign(org_id, epoch_size)
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "C_concurrent_unrelated", org_id,
                    idx, None, None, 0.0, rng,
                )
        stream.append(
            SynchronizedEpoch(
                epoch_id=epoch_id,
                scenario="C_concurrent_unrelated",
                orgs=orgs,
                ground_truth_coordinated=False,
                description=f"Concurrent unrelated: org_1..2={ddos_cls} vs org_4..5={other_cls}.",
            )
        )
        epoch_id += 1

    # Scenario D: Unseen holdout zero-day attacks across >= 3 orgs spanning IF and PCA
    d_org_sets = [
        ("org_1", "org_3", "org_4"),
        ("org_2", "org_3", "org_5"),
        ("org_1", "org_2", "org_4", "org_5"),
        ("org_1", "org_4", "org_5"),
    ]
    for step in range(epochs_per_scenario):
        atk_cls, atk_fam = holdout_attacks[step % len(holdout_attacks)]
        attacked_orgs = set(d_org_sets[step % len(d_org_sets)])
        orgs = {}
        for org_id in ORG_IDS:
            if org_id in attacked_orgs:
                idx = np.concatenate([
                    cursor.draw_benign(org_id, n_benign_mix),
                    cursor.draw_attack(atk_cls, n_attack),
                ])
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "D_unseen_holdout", org_id,
                    idx, atk_cls, atk_fam, n_attack / epoch_size, rng,
                )
            else:
                idx = cursor.draw_benign(org_id, epoch_size)
                orgs[org_id] = _make_org_epoch(
                    X_all, labels_all, epoch_id, "D_unseen_holdout", org_id,
                    idx, None, None, 0.0, rng,
                )
        stream.append(
            SynchronizedEpoch(
                epoch_id=epoch_id,
                scenario="D_unseen_holdout",
                orgs=orgs,
                ground_truth_coordinated=True,
                description=f"Unseen holdout {atk_cls} across {sorted(attacked_orgs)}.",
            )
        )
        epoch_id += 1

    return stream
