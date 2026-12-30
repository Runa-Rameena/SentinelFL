"""Layer 3 (Behavioural Profiling): Detector-agnostic 8-group ECDF tail-surprisal profiler.

What it does:
    Implements `UnifiedECDFProfiler`, which fits per-feature empirical CDFs on
    clean benign data and transforms each flow record into an 8-dimensional
    non-negative unit-ball behavioural profile vector `u_w in R^8_{>=0}` with
    `||u_w||_2 <= 1` via rank-based two-sided tail p-values and log-surprisal
    aggregation over the 8 `FEATURE_GROUPS`.

Why it exists:
    Heterogeneous Layer 2 detectors (IF, PCA-SPE, Sparse-AE, Masked-AE) produce
    incommensurable raw anomaly scores. `UnifiedECDFProfiler` provides a
    model-agnostic, bounded-sensitivity (`||u_w||_2 <= 1`) behavioural signature
    that allows different detector families to corroborate attacks without
    sharing raw flows or model gradients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelfl.layer1_data.preprocessing import FeaturePreprocessor
from sentinelfl.layer1_data.schema import GROUP_INDICES, GROUP_NAMES, RAW_FEATURE_NAMES


class UnifiedECDFProfiler:
    """Detector-agnostic 8-group ECDF behavioural profiler.

    Fits per-feature benign ECDFs on `train` (or `val`) preprocessed features.
    For each flow record x, computes:
      1. Rank-based two-sided tail p-value p_j in (0, 1] for each of the 39 features.
      2. Surprisal t_j = -ln(p_j) >= 0.
      3. Group average d_g = (1 / |g|) * sum_{j in g} t_j for each of the 8 FEATURE_GROUPS.
      4. Normalized distribution pi_g = d_g / (sum_h d_h + 1e-8).
      5. Unit-ball profile vector u_g = sqrt(pi_g) >= 0 so u in R^8_{>=0} with ||u||_2 <= 1.
    """

    def __init__(
        self,
        preprocessor: FeaturePreprocessor | None = None,
        std_floor: float = 1e-6,
        apply_log1p: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self.preprocessor = preprocessor
        self.std_floor = float(std_floor)
        self.apply_log1p = bool(apply_log1p)
        self.eps = float(eps)

        self.ref_sorted_: list[np.ndarray] | None = None
        self.n_ref_: int = 0
        self._group_index_arrays: tuple[np.ndarray, ...] = tuple(
            np.asarray(GROUP_INDICES[g], dtype=np.intp) for g in GROUP_NAMES
        )

    def fit(self, X_benign: pd.DataFrame | np.ndarray) -> "UnifiedECDFProfiler":
        """Fit per-feature benign ECDFs on clean BENIGN reference data."""
        if self.preprocessor is None:
            self.preprocessor = FeaturePreprocessor(
                std_floor=self.std_floor,
                apply_log1p=self.apply_log1p,
            )
            X_scaled = self.preprocessor.fit_transform(X_benign)
        else:
            if self.preprocessor.mean_ is None or self.preprocessor.scale_ is None:
                X_scaled = self.preprocessor.fit_transform(X_benign)
            else:
                X_scaled = self.preprocessor.transform(X_benign)

        if X_scaled.shape[0] == 0:
            raise ValueError("Cannot fit UnifiedECDFProfiler on empty reference data")
        if X_scaled.shape[1] != len(RAW_FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(RAW_FEATURE_NAMES)} features, got {X_scaled.shape[1]}"
            )

        self.n_ref_ = int(X_scaled.shape[0])
        self.ref_sorted_ = [
            np.sort(X_scaled[:, j].astype(np.float64, copy=True))
            for j in range(X_scaled.shape[1])
        ]
        return self

    def _check_fitted(self) -> None:
        if self.preprocessor is None or self.ref_sorted_ is None or self.n_ref_ <= 0:
            raise RuntimeError("UnifiedECDFProfiler must be fitted before transform")

    def compute_pvalues(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute rank-based two-sided tail p-values p_j in (0, 1] for all 39 features."""
        self._check_fitted()
        assert self.preprocessor is not None and self.ref_sorted_ is not None

        X_scaled = self.preprocessor.transform(X)
        n_rows, n_cols = X_scaled.shape
        pvals = np.empty((n_rows, n_cols), dtype=np.float64)
        denom = float(self.n_ref_ + 1)

        for j in range(n_cols):
            ref = self.ref_sorted_[j]
            vals = X_scaled[:, j].astype(np.float64, copy=False)
            c_le = np.searchsorted(ref, vals, side="right")
            c_ge = self.n_ref_ - np.searchsorted(ref, vals, side="left")
            p_lower = (c_le + 1.0) / denom
            p_upper = (c_ge + 1.0) / denom
            pvals[:, j] = np.minimum(1.0, 2.0 * np.minimum(p_lower, p_upper))

        return pvals

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute 8-dim non-negative L2<=1 behavioural profile vectors u_w for rows in X."""
        pvals = self.compute_pvalues(X)
        surprisal = -np.log(pvals)

        n_rows = surprisal.shape[0]
        group_means = np.empty((n_rows, len(self._group_index_arrays)), dtype=np.float64)
        for g_idx, feat_idx in enumerate(self._group_index_arrays):
            group_means[:, g_idx] = np.mean(surprisal[:, feat_idx], axis=1)

        denom = np.sum(group_means, axis=1, keepdims=True) + self.eps
        pi = group_means / denom
        u = np.sqrt(np.maximum(pi, 0.0))
        return u.astype(np.float64, copy=False)

    def profile(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Alias for transform(X) returning shape (n_rows, 8)."""
        return self.transform(X)
