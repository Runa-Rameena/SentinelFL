"""Layer 1 (Preprocessing): Leak-free feature sanitization, log1p compression, and scaling.

What it does:
    Provides `clean_features` (row-wise NaN/Inf sanitization + `log1p` compression
    on heavy-tailed features) and `FeaturePreprocessor` (StandardScaler with a
    variance floor fitted strictly on local training data).

Why it exists:
    IoT flow features span many orders of magnitude and contain near-constant
    protocol flags. Fitting scaling statistics strictly on local benign `train`
    splits prevents validation/test leakage, while `std_floor` avoids division
    by zero on sparse flags.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from sentinelfl.layer1_data.schema import (
    LOG1P_FEATURES,
    RAW_FEATURE_NAMES,
    _LOG1P_INDICES,
)


def _to_float32_array(
    data: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str] = RAW_FEATURE_NAMES,
) -> np.ndarray:
    """Extract a contiguous float32 2D array in canonical feature order."""
    if isinstance(data, pd.DataFrame):
        arr = data.loc[:, list(feature_names)].to_numpy(dtype=np.float32, copy=True)
    else:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(feature_names):
            raise ValueError(
                f"Expected 2D array with {len(feature_names)} columns, got shape {arr.shape}"
            )
        arr = arr.copy()
    return arr


def clean_features(
    data: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str] = RAW_FEATURE_NAMES,
    apply_log1p: bool = True,
) -> np.ndarray:
    """Sanitize inf/-inf/NaN to 0.0 and apply log1p to heavy-tailed non-negative features.

    This operation is purely row-wise and leak-free.
    """
    arr = _to_float32_array(data, feature_names=feature_names)
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if apply_log1p:
        idx_map = (
            _LOG1P_INDICES
            if tuple(feature_names) == RAW_FEATURE_NAMES
            else tuple(i for i, f in enumerate(feature_names) if f in LOG1P_FEATURES)
        )
        if idx_map:
            sub = np.maximum(arr[:, idx_map], np.float32(0.0))
            arr[:, idx_map] = np.log1p(sub)

    return arr


class FeaturePreprocessor:
    """Leak-free feature cleaner + StandardScaler with a variance floor.

    Fits mean and standard deviation strictly on training data, clamping std
    to at least `std_floor` (default 1e-6) to prevent division by zero on
    near-constant columns such as rare protocol flags.
    """

    def __init__(self, std_floor: float = 1e-6, apply_log1p: bool = True) -> None:
        if std_floor <= 0:
            raise ValueError("std_floor must be positive")
        self.std_floor = float(std_floor)
        self.apply_log1p = bool(apply_log1p)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X_train: pd.DataFrame | np.ndarray) -> "FeaturePreprocessor":
        """Compute per-feature mean and floored std on training data only."""
        cleaned = clean_features(X_train, apply_log1p=self.apply_log1p)
        if cleaned.shape[0] == 0:
            raise ValueError("Cannot fit FeaturePreprocessor on empty array")
        mean = cleaned.mean(axis=0, dtype=np.float64)
        std = cleaned.std(axis=0, dtype=np.float64)
        scale = np.maximum(std, self.std_floor)
        self.mean_ = mean.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Clean and standardize features using fitted training statistics."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("FeaturePreprocessor must be fitted before transform")
        cleaned = clean_features(X, apply_log1p=self.apply_log1p)
        return ((cleaned - self.mean_) / self.scale_).astype(np.float32, copy=False)

    def fit_transform(self, X_train: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Fit on training data and return standardized float32 features."""
        return self.fit(X_train).transform(X_train)
