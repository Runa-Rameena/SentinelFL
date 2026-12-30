"""Layer 5 (Similarity & Gating): Alert-count gating, unbiased profile similarity, and threshold calibration.

What it does:
    Implements:
      - `_extract_vector`: Normalizes `DPRelease` or raw numpy/sequence payloads.
      - `filter_reporting_orgs`: Enforces the minimum noisy-alert gate `m_tilde >= m_min`.
      - `pairwise_profile_similarity`: Computes the count-normalized inner product
        `<S_tilde_i, S_tilde_j> / (max(m_tilde_i, m_min) * max(m_tilde_j, m_min))`
        without clamping `S_tilde` so zero-mean DP noise remains unbiased.
      - `calibrate_threshold` & `calibrate_from_raw_benign`: Quantile calibration
        of `tau_sim` or `tau_score` under exact DP noise and gating.

Why it exists:
    Naive cosine similarity divides by `||S_tilde||`, which explodes or flips sign
    when `S_tilde` is dominated by zero-mean DP noise on benign epochs. Count-
    normalized inner product with `m_min` gating prevents low-count noise spikes
    from triggering false corroboration.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from sentinelfl.layer4_privacy.gaussian_dp import (
    BYTES_PER_FLOAT,
    PROFILE_DIM,
    DPMechanism,
    DPRelease,
)

DEFAULT_M_MIN: float = 8.0
DEFAULT_SIM_THRESHOLD: float = 0.35
DEFAULT_SCORE_THRESHOLD: float = 0.50
DEFAULT_CALIBRATION_QUANTILE: float = 0.95


def _extract_vector(payload: DPRelease | np.ndarray | Sequence[float]) -> tuple[np.ndarray, int]:
    """Normalize a per-org payload into (float64 1D vector, bytes_sent)."""
    if isinstance(payload, DPRelease):
        vec = np.asarray(payload.noisy_vector, dtype=np.float64)
        return vec, int(payload.bytes_sent)
    vec = np.asarray(payload, dtype=np.float64)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D payload vector, got shape {vec.shape}")
    return vec, int(vec.size * BYTES_PER_FLOAT)


def filter_reporting_orgs(
    vecs: Mapping[str, np.ndarray],
    org_order: Sequence[str],
    m_min: float = DEFAULT_M_MIN,
    count_index: int = PROFILE_DIM,
) -> tuple[str, ...]:
    """Return orgs in `org_order` that pass the minimum noisy-alert gate `m_tilde >= m_min`."""
    return tuple(org for org in org_order if float(vecs[org][count_index]) >= m_min)


def pairwise_profile_similarity(
    vec_i: np.ndarray,
    vec_j: np.ndarray,
    m_min: float = DEFAULT_M_MIN,
) -> float:
    """Count-normalized inner product on the 8 profile coordinates only.

    sim(i, j) = <S_tilde_i, S_tilde_j> / (max(m_tilde_i, m_min) * max(m_tilde_j, m_min))
    No non-negativity clamping is applied to S_tilde so zero-mean DP noise remains unbiased.
    """
    if vec_i.shape[0] < PROFILE_DIM + 1 or vec_j.shape[0] < PROFILE_DIM + 1:
        raise ValueError(
            f"Profile payloads must have length >= {PROFILE_DIM + 1}, "
            f"got {vec_i.shape[0]} and {vec_j.shape[0]}"
        )
    s_i = vec_i[:PROFILE_DIM]
    s_j = vec_j[:PROFILE_DIM]
    denom_i = max(float(vec_i[PROFILE_DIM]), m_min)
    denom_j = max(float(vec_j[PROFILE_DIM]), m_min)
    return float(np.dot(s_i, s_j) / (denom_i * denom_j))


def calibrate_threshold(
    baseline: str,
    benign_payloads: Sequence[Mapping[str, DPRelease | np.ndarray | Sequence[float]]],
    m_min: float = DEFAULT_M_MIN,
    quantile: float = DEFAULT_CALIBRATION_QUANTILE,
) -> float | None:
    """Calibrate tau_sim or tau_score from already-privatized benign epoch payloads."""
    if baseline in ("local_only", "binary"):
        return None

    q = float(quantile)
    samples: list[float] = []

    for epoch_payloads in benign_payloads:
        vecs = {org: _extract_vector(p)[0] for org, p in epoch_payloads.items()}
        if baseline == "calibrated_score":
            for vec in vecs.values():
                if float(vec[1]) >= m_min:
                    samples.append(float(vec[0] / max(float(vec[1]), m_min)))
        else:
            reporting = sorted(
                org for org, vec in vecs.items() if float(vec[PROFILE_DIM]) >= m_min
            )
            for i_pos in range(len(reporting)):
                for j_pos in range(i_pos + 1, len(reporting)):
                    sim = pairwise_profile_similarity(
                        vecs[reporting[i_pos]],
                        vecs[reporting[j_pos]],
                        m_min=m_min,
                    )
                    samples.append(sim)

    if samples:
        return float(np.quantile(np.asarray(samples, dtype=np.float64), q))
    if baseline == "calibrated_score":
        return DEFAULT_SCORE_THRESHOLD
    return DEFAULT_SIM_THRESHOLD


def calibrate_from_raw_benign(
    baseline: str,
    raw_benign_epochs: Sequence[Mapping[str, np.ndarray]],
    dp_mechanism: DPMechanism,
    m_min: float = DEFAULT_M_MIN,
    n_repeats: int = 50,
    quantile: float = DEFAULT_CALIBRATION_QUANTILE,
    seed: int = 0,
) -> float | None:
    """Calibrate tau_sim or tau_score under Monte Carlo draws of the exact DP noise + gate."""
    if baseline in ("local_only", "binary"):
        return None
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")

    rng = np.random.default_rng(seed)
    noisy_epochs: list[dict[str, np.ndarray]] = []
    repeats = 1 if dp_mechanism.sigma == 0.0 else n_repeats
    for _ in range(repeats):
        for raw_epoch in raw_benign_epochs:
            noisy_epochs.append(
                {
                    org: dp_mechanism.privatize_vector(vec, rng=rng)
                    for org, vec in raw_epoch.items()
                }
            )
    return calibrate_threshold(
        baseline=baseline,
        benign_payloads=noisy_epochs,
        m_min=m_min,
        quantile=quantile,
    )
