"""Layer 4 (Differential Privacy): Flow-record-level Gaussian DP with RDP accounting.

What it does:
    Implements `DPMechanism`, `DPRelease`, epoch sum aggregators
    (`compute_epoch_sum`, `compute_score_epoch_sum`), and analytical Renyi
    Differential Privacy (RDP) calibration (`calibrate_gaussian_sigma`,
    `rdp_to_dp`, `rdp_epsilon`, `parallel_composition_epsilon`) with bounded
    L2 sensitivity `SENSITIVITY_L2 = sqrt(2)`.

Why it exists:
    Protects individual flow records before any summary leaves an organisation's
    perimeter. By releasing a noisy 9D vector (8D behavioural profile sum + 1D
    alert count) on *every* disjoint epoch (even when `m_{i,t} == 0`), it
    prevents silence-based inference and bounds total privacy loss via parallel
    composition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_DELTA: float = 1e-5
DEFAULT_EPOCH_SIZE: int = 200
PROFILE_DIM: int = 8
PAYLOAD_DIM: int = 9  # 8 behavioural profile coordinates + 1 alert count coordinate
SENSITIVITY_L2: float = math.sqrt(2.0)
SUPPORTED_EPSILONS: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, float("inf"))
BYTES_PER_FLOAT: int = 8  # float64 wire representation


def rdp_epsilon(
    alpha: float,
    sigma: float,
    sensitivity: float = SENSITIVITY_L2,
) -> float:
    """Compute Renyi Differential Privacy (RDP) guarantee at order alpha > 1.

    For a Gaussian mechanism with noise std `sigma` and L2 sensitivity `sensitivity`:
        eps_RDP(alpha) = alpha * sensitivity^2 / (2 * sigma^2).
    """
    if alpha <= 1.0:
        raise ValueError(f"RDP order alpha must be > 1, got {alpha}")
    if sensitivity < 0.0:
        raise ValueError(f"sensitivity must be non-negative, got {sensitivity}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if sigma == 0.0:
        return float("inf") if sensitivity > 0.0 else 0.0
    return float(alpha * (sensitivity ** 2) / (2.0 * (sigma ** 2)))


def rdp_to_dp(
    sigma: float,
    delta: float = DEFAULT_DELTA,
    sensitivity: float = SENSITIVITY_L2,
) -> tuple[float, float]:
    """Convert Gaussian mechanism RDP to tightest (epsilon, delta)-DP (Mironov, 2017).

    Minimizes `eps_RDP(alpha) + ln(1/delta) / (alpha - 1)` analytically over alpha > 1.
    Returns `(epsilon, optimal_alpha)`.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if sensitivity < 0.0:
        raise ValueError(f"sensitivity must be non-negative, got {sensitivity}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if sigma == 0.0:
        return (float("inf"), float("nan")) if sensitivity > 0.0 else (0.0, float("inf"))
    if sensitivity == 0.0:
        return (0.0, float("inf"))

    log_inv_delta = math.log(1.0 / delta)
    c = (sensitivity ** 2) / (2.0 * (sigma ** 2))
    optimal_alpha = 1.0 + math.sqrt(log_inv_delta / c)
    epsilon = rdp_epsilon(optimal_alpha, sigma=sigma, sensitivity=sensitivity) + (
        log_inv_delta / (optimal_alpha - 1.0)
    )
    return float(epsilon), float(optimal_alpha)


def calibrate_gaussian_sigma(
    epsilon: float,
    delta: float = DEFAULT_DELTA,
    sensitivity: float = SENSITIVITY_L2,
) -> float:
    """Calibrate Gaussian noise std `sigma_eff` to achieve (epsilon, delta)-DP via RDP.

    Solves `min_{alpha > 1} [alpha * sensitivity^2 / (2 * sigma^2) + ln(1/delta) / (alpha - 1)] = epsilon`.
    When `epsilon == inf`, returns `0.0` (noiseless non-DP regime).
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if sensitivity < 0.0:
        raise ValueError(f"sensitivity must be non-negative, got {sensitivity}")

    if math.isinf(epsilon) or sensitivity == 0.0:
        return 0.0

    log_inv_delta = math.log(1.0 / delta)
    denom = math.sqrt(2.0 * (epsilon + log_inv_delta)) - math.sqrt(2.0 * log_inv_delta)
    if denom <= 0.0:
        raise RuntimeError("Numerical underflow during RDP sigma calibration")
    return float(sensitivity / denom)


def parallel_composition_epsilon(epoch_epsilons: list[float] | tuple[float, ...]) -> float:
    """Return total epsilon across disjoint epochs via parallel composition (max over epochs)."""
    if not epoch_epsilons:
        return 0.0
    return float(max(epoch_epsilons))


def compute_epoch_sum(
    alerts: np.ndarray,
    profiles: np.ndarray,
    tol: float = 1e-5,
) -> np.ndarray:
    """Compute unnoised 9D epoch sum Z_{i,t} = sum_{w} a_w * (u_w, 1) in R^9.

    Args:
        alerts: Boolean or {0, 1} array of shape (W,).
        profiles: Non-negative array of shape (W, 8) with ||u_w||_2 <= 1.
        tol: Numerical tolerance for non-negativity and unit-norm checks.

    Returns:
        float64 array of shape (9,) where [:8] is sum of flagged profiles and [8] is count m_{i,t}.
        Returns all zeros when m_{i,t} == 0.
    """
    alerts_arr = np.asarray(alerts)
    if alerts_arr.ndim != 1:
        raise ValueError(f"alerts must be 1D, got shape {alerts_arr.shape}")

    prof_arr = np.asarray(profiles, dtype=np.float64)
    if prof_arr.ndim != 2 or prof_arr.shape != (alerts_arr.shape[0], PROFILE_DIM):
        raise ValueError(
            f"profiles must have shape ({alerts_arr.shape[0]}, {PROFILE_DIM}), got {prof_arr.shape}"
        )

    mask = alerts_arr.astype(bool)
    if not np.any(mask):
        return np.zeros(PAYLOAD_DIM, dtype=np.float64)

    flagged_profiles = prof_arr[mask]
    if np.any(flagged_profiles < -tol):
        min_val = float(flagged_profiles.min())
        raise ValueError(f"Profiles must be non-negative (min={min_val:.6g})")
    flagged_profiles = np.maximum(flagged_profiles, 0.0)

    norms = np.linalg.norm(flagged_profiles, axis=1)
    max_norm = float(norms.max())
    if max_norm > 1.0 + tol:
        raise ValueError(f"Profile L2 norm must be <= 1.0 for Delta_2=sqrt(2), got {max_norm:.6g}")

    out = np.empty(PAYLOAD_DIM, dtype=np.float64)
    out[:PROFILE_DIM] = flagged_profiles.sum(axis=0, dtype=np.float64)
    out[PROFILE_DIM] = float(mask.sum())
    return out


def compute_score_epoch_sum(
    alerts: np.ndarray,
    calibrated_scores: np.ndarray,
    tol: float = 1e-5,
) -> np.ndarray:
    """Compute unnoised 2D epoch sum sum_w a_w * (q_w, 1) for the `calibrated_score` baseline.

    Because q_w in [0, 1], the L2 sensitivity is also bounded by sqrt(1^2 + 1^2) = sqrt(2).
    """
    alerts_arr = np.asarray(alerts)
    if alerts_arr.ndim != 1:
        raise ValueError(f"alerts must be 1D, got shape {alerts_arr.shape}")

    scores_arr = np.asarray(calibrated_scores, dtype=np.float64)
    if scores_arr.shape != alerts_arr.shape:
        raise ValueError(
            f"calibrated_scores must have shape {alerts_arr.shape}, got {scores_arr.shape}"
        )

    mask = alerts_arr.astype(bool)
    if not np.any(mask):
        return np.zeros(2, dtype=np.float64)

    flagged_scores = scores_arr[mask]
    if np.any(flagged_scores < -tol) or np.any(flagged_scores > 1.0 + tol):
        raise ValueError("calibrated_scores must lie in [0, 1]")
    flagged_scores = np.clip(flagged_scores, 0.0, 1.0)

    return np.array([float(flagged_scores.sum()), float(mask.sum())], dtype=np.float64)


@dataclass(frozen=True)
class DPRelease:
    """Single-org, single-epoch privatized release sent to the Central Coordinator."""

    noisy_vector: np.ndarray
    raw_count: int
    epsilon: float
    delta: float
    sigma: float
    bytes_sent: int

    @property
    def noisy_profile_sum(self) -> np.ndarray:
        """Noisy 8D behavioural profile sum \\tilde{S}_{i,t}."""
        if self.noisy_vector.shape[0] != PAYLOAD_DIM:
            raise AttributeError("noisy_profile_sum is only defined for 9D profile payloads")
        return self.noisy_vector[:PROFILE_DIM]

    @property
    def noisy_count(self) -> float:
        """Noisy alert count \\tilde{m}_{i,t}."""
        return float(self.noisy_vector[-1])


class DPMechanism:
    """Flow-record-level Gaussian DP mechanism over disjoint epochs."""

    def __init__(
        self,
        epsilon: float = 2.0,
        delta: float = DEFAULT_DELTA,
        sensitivity: float = SENSITIVITY_L2,
        seed: int | None = None,
    ) -> None:
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.sensitivity = float(sensitivity)
        self.sigma = calibrate_gaussian_sigma(
            epsilon=self.epsilon,
            delta=self.delta,
            sensitivity=self.sensitivity,
        )
        self._rng = np.random.default_rng(seed)

    def achieved_epsilon(self, delta: float | None = None) -> float:
        """Audit the achieved (epsilon, delta)-DP guarantee from `self.sigma`."""
        target_delta = self.delta if delta is None else float(delta)
        eps, _ = rdp_to_dp(sigma=self.sigma, delta=target_delta, sensitivity=self.sensitivity)
        return eps

    def privatize_vector(
        self,
        vector: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Add isotropic Gaussian noise N(0, sigma^2 I) to a summary vector."""
        arr = np.asarray(vector, dtype=np.float64).copy()
        if self.sigma == 0.0:
            return arr
        gen = self._rng if rng is None else rng
        noise = gen.normal(loc=0.0, scale=self.sigma, size=arr.shape)
        return arr + noise

    def release_epoch(
        self,
        alerts: np.ndarray,
        profiles: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> DPRelease:
        """Release Z_{i,t} + N(0, sigma^2 I_9) for EVERY epoch (even when m_{i,t} == 0)."""
        raw_sum = compute_epoch_sum(alerts=alerts, profiles=profiles)
        noisy = self.privatize_vector(raw_sum, rng=rng)
        return DPRelease(
            noisy_vector=noisy,
            raw_count=int(round(float(raw_sum[PROFILE_DIM]))),
            epsilon=self.epsilon,
            delta=self.delta,
            sigma=self.sigma,
            bytes_sent=int(noisy.size * BYTES_PER_FLOAT),
        )

    def release_score_epoch(
        self,
        alerts: np.ndarray,
        calibrated_scores: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> DPRelease:
        """Release 2D DP sum (sum a_w q_w, sum a_w) + N(0, sigma^2 I_2) for `calibrated_score`."""
        raw_sum = compute_score_epoch_sum(alerts=alerts, calibrated_scores=calibrated_scores)
        noisy = self.privatize_vector(raw_sum, rng=rng)
        return DPRelease(
            noisy_vector=noisy,
            raw_count=int(round(float(raw_sum[1]))),
            epsilon=self.epsilon,
            delta=self.delta,
            sigma=self.sigma,
            bytes_sent=int(noisy.size * BYTES_PER_FLOAT),
        )

    def release_binary_epoch(
        self,
        alerts: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> DPRelease:
        """Release 1D DP alert count sum_w a_w + N(0, sigma^2) for the `binary` baseline.

        Note: Caller should instantiate DPMechanism with `sensitivity=1.0` for 1D count.
        """
        alerts_arr = np.asarray(alerts, dtype=bool)
        if alerts_arr.ndim != 1:
            raise ValueError(f"alerts must be 1D, got shape {alerts_arr.shape}")
        raw_count = int(alerts_arr.sum())
        raw_vec = np.array([float(raw_count)], dtype=np.float64)
        noisy = self.privatize_vector(raw_vec, rng=rng)
        return DPRelease(
            noisy_vector=noisy,
            raw_count=raw_count,
            epsilon=self.epsilon,
            delta=self.delta,
            sigma=self.sigma,
            bytes_sent=int(noisy.size * BYTES_PER_FLOAT),
        )
