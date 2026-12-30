"""Layer 5 (Corroboration Baselines): CentralCoordinator across all 5 SentinelFL baselines.

What it does:
    Implements `CentralCoordinator` and `CoordinationDecision`, supporting all 5
    comparison baselines (`local_only`, `binary`, `calibrated_score`,
    `profile_nondp`, `dp_profile`) over synchronized multi-org epoch payloads.

Why it exists:
    Provides a unified, apples-to-apples corroboration engine so the proposed
    `dp_profile` k-clique mechanism can be benchmarked directly against simpler
    cross-org coordination baselines under identical DP noise and gating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from sentinelfl.layer4_privacy.gaussian_dp import (
    PROFILE_DIM,
    DPMechanism,
    DPRelease,
)
from sentinelfl.layer5_corroboration.clique_detector import find_k_clique_nodes
from sentinelfl.layer5_corroboration.similarity import (
    DEFAULT_CALIBRATION_QUANTILE,
    DEFAULT_M_MIN,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_SIM_THRESHOLD,
    _extract_vector,
    calibrate_from_raw_benign as _calibrate_from_raw_benign,
    calibrate_threshold as _calibrate_threshold,
    filter_reporting_orgs,
    pairwise_profile_similarity,
)

BASELINE_NAMES: tuple[str, ...] = (
    "local_only",
    "binary",
    "calibrated_score",
    "profile_nondp",
    "dp_profile",
)


@dataclass(frozen=True)
class CoordinationDecision:
    """Output of CentralCoordinator for a single synchronized epoch."""

    baseline: str
    k: int
    m_min: float
    threshold: float | None
    reporting_orgs: tuple[str, ...]
    corroborated: bool
    corroborated_orgs: tuple[str, ...]
    similarity_matrix: np.ndarray | None
    org_order: tuple[str, ...]
    bytes_received: int


class CentralCoordinator:
    """Central Coordinator supporting all 5 SentinelFL evaluation baselines."""

    def __init__(
        self,
        baseline: str = "dp_profile",
        k: int = 3,
        m_min: float = DEFAULT_M_MIN,
        threshold: float | None = None,
        calibration_quantile: float = DEFAULT_CALIBRATION_QUANTILE,
    ) -> None:
        if baseline not in BASELINE_NAMES:
            raise ValueError(f"Unknown baseline {baseline!r}; expected one of {BASELINE_NAMES}")
        if k < 1:
            raise ValueError(f"Clique/quorum size k must be >= 1, got {k}")
        if m_min <= 0.0:
            raise ValueError(f"m_min must be positive, got {m_min}")
        if not (0.0 < calibration_quantile <= 1.0):
            raise ValueError(f"calibration_quantile must be in (0, 1], got {calibration_quantile}")

        self.baseline = baseline
        self.k = int(k)
        self.m_min = float(m_min)
        self.calibration_quantile = float(calibration_quantile)

        if threshold is not None:
            self.threshold: float | None = float(threshold)
        elif baseline in ("dp_profile", "profile_nondp"):
            self.threshold = DEFAULT_SIM_THRESHOLD
        elif baseline == "calibrated_score":
            self.threshold = DEFAULT_SCORE_THRESHOLD
        else:
            self.threshold = None

    def calibrate_threshold(
        self,
        benign_payloads: Sequence[Mapping[str, DPRelease | np.ndarray | Sequence[float]]],
        quantile: float | None = None,
    ) -> float | None:
        """Calibrate tau_sim or tau_score from already-privatized benign epoch payloads."""
        q = self.calibration_quantile if quantile is None else float(quantile)
        self.threshold = _calibrate_threshold(
            baseline=self.baseline,
            benign_payloads=benign_payloads,
            m_min=self.m_min,
            quantile=q,
        )
        return self.threshold

    def calibrate_from_raw_benign(
        self,
        raw_benign_epochs: Sequence[Mapping[str, np.ndarray]],
        dp_mechanism: DPMechanism,
        n_repeats: int = 50,
        quantile: float | None = None,
        seed: int = 0,
    ) -> float | None:
        """Calibrate tau_sim or tau_score under Monte Carlo draws of the exact DP noise + gate."""
        q = self.calibration_quantile if quantile is None else float(quantile)
        self.threshold = _calibrate_from_raw_benign(
            baseline=self.baseline,
            raw_benign_epochs=raw_benign_epochs,
            dp_mechanism=dp_mechanism,
            m_min=self.m_min,
            n_repeats=n_repeats,
            quantile=q,
            seed=seed,
        )
        return self.threshold

    def evaluate_epoch(
        self,
        payloads: Mapping[str, DPRelease | np.ndarray | Sequence[float]],
    ) -> CoordinationDecision:
        """Evaluate a single synchronized epoch across all organisations."""
        org_order = tuple(sorted(payloads.keys()))
        if self.baseline == "local_only":
            return CoordinationDecision(
                baseline=self.baseline,
                k=self.k,
                m_min=self.m_min,
                threshold=None,
                reporting_orgs=(),
                corroborated=False,
                corroborated_orgs=(),
                similarity_matrix=None,
                org_order=org_order,
                bytes_received=0,
            )

        vecs: dict[str, np.ndarray] = {}
        total_bytes = 0
        for org in org_order:
            vec, n_bytes = _extract_vector(payloads[org])
            vecs[org] = vec
            total_bytes += n_bytes

        if self.baseline == "binary":
            reporting = filter_reporting_orgs(vecs, org_order, m_min=self.m_min, count_index=-1)
            corroborated = len(reporting) >= self.k
            return CoordinationDecision(
                baseline=self.baseline,
                k=self.k,
                m_min=self.m_min,
                threshold=None,
                reporting_orgs=reporting,
                corroborated=corroborated,
                corroborated_orgs=reporting if corroborated else (),
                similarity_matrix=None,
                org_order=org_order,
                bytes_received=total_bytes,
            )

        if self.baseline == "calibrated_score":
            tau = DEFAULT_SCORE_THRESHOLD if self.threshold is None else self.threshold
            reporting = filter_reporting_orgs(vecs, org_order, m_min=self.m_min, count_index=1)
            q_bars = {
                org: float(vecs[org][0] / max(float(vecs[org][1]), self.m_min))
                for org in reporting
            }
            passing = tuple(org for org in reporting if q_bars[org] >= tau)
            corroborated = len(passing) >= self.k
            return CoordinationDecision(
                baseline=self.baseline,
                k=self.k,
                m_min=self.m_min,
                threshold=tau,
                reporting_orgs=reporting,
                corroborated=corroborated,
                corroborated_orgs=passing if corroborated else (),
                similarity_matrix=None,
                org_order=org_order,
                bytes_received=total_bytes,
            )

        # profile_nondp and dp_profile (SentinelFL)
        tau = DEFAULT_SIM_THRESHOLD if self.threshold is None else self.threshold
        reporting = filter_reporting_orgs(
            vecs, org_order, m_min=self.m_min, count_index=PROFILE_DIM
        )

        n_orgs = len(org_order)
        sim_matrix = np.full((n_orgs, n_orgs), np.nan, dtype=np.float64)
        org_to_idx = {org: idx for idx, org in enumerate(org_order)}

        for i_pos in range(len(reporting)):
            org_i = reporting[i_pos]
            idx_i = org_to_idx[org_i]
            sim_matrix[idx_i, idx_i] = pairwise_profile_similarity(
                vecs[org_i], vecs[org_i], m_min=self.m_min
            )
            for j_pos in range(i_pos + 1, len(reporting)):
                org_j = reporting[j_pos]
                idx_j = org_to_idx[org_j]
                sim = pairwise_profile_similarity(
                    vecs[org_i], vecs[org_j], m_min=self.m_min
                )
                sim_matrix[idx_i, idx_j] = sim
                sim_matrix[idx_j, idx_i] = sim

        clique_orgs = find_k_clique_nodes(
            reporting_orgs=reporting,
            sim_matrix=sim_matrix,
            org_to_idx=org_to_idx,
            threshold=tau,
            k=self.k,
        )
        return CoordinationDecision(
            baseline=self.baseline,
            k=self.k,
            m_min=self.m_min,
            threshold=tau,
            reporting_orgs=reporting,
            corroborated=len(clique_orgs) >= self.k,
            corroborated_orgs=clique_orgs,
            similarity_matrix=sim_matrix,
            org_order=org_order,
            bytes_received=total_bytes,
        )
