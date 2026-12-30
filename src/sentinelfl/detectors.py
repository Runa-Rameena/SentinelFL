"""Stage 1 heterogeneous per-organisation anomaly detectors and ECDF score calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sentinelfl.features import FeaturePreprocessor
from sentinelfl.layer2_detectors import (
    BaseOrgDetector,
    IsolationForestDetector,
    MaskedAutoencoderDetector,
    PCASPEDetector,
    SparseAutoencoderDetector,
    create_detector,
    normalize_detector_kind,
)


class OrgDetector:
    """Backward-compatible facade for heterogeneous per-organisation anomaly detectors.

    Supports:
      - kind='if' (or 'isolation_forest'): Isolation Forest.
      - kind='pca' (or 'pca_spe'): PCA-SPE reconstruction error.
      - kind='sparse_ae': Sparse Autoencoder (MSE + L1 hidden activation penalty).
      - kind='masked_ae': Masked Autoencoder (random feature masking during training).
    """

    def __init__(
        self,
        kind: str,
        target_fpr: float = 0.015,
        n_estimators: int = 100,
        max_samples: int | float | str = 256,
        n_components: int | float = 0.95,
        std_floor: float = 1e-6,
        apply_log1p: bool = True,
        random_state: int = 42,
        org_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._detector: BaseOrgDetector = create_detector(
            kind,
            target_fpr=target_fpr,
            n_estimators=n_estimators,
            max_samples=max_samples,
            n_components=n_components,
            std_floor=std_floor,
            apply_log1p=apply_log1p,
            random_state=random_state,
            org_id=org_id,
            **kwargs,
        )
        self.kind = self._detector.kind
        self.target_fpr = self._detector.target_fpr
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.n_components = n_components
        self.std_floor = self._detector.std_floor
        self.apply_log1p = self._detector.apply_log1p
        self.random_state = self._detector.random_state
        self.org_id = self._detector.org_id

    @property
    def preprocessor(self) -> FeaturePreprocessor | None:
        return self._detector.preprocessor

    @property
    def model_(self) -> object | None:
        return self._detector.model_

    @property
    def pca_mean_(self) -> np.ndarray | None:
        return getattr(self._detector, "pca_mean_", None)

    @property
    def pca_components_(self) -> np.ndarray | None:
        return getattr(self._detector, "pca_components_", None)

    @property
    def threshold_(self) -> float | None:
        return self._detector.threshold_

    @property
    def val_scores_sorted_(self) -> np.ndarray | None:
        return self._detector.val_scores_sorted_

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
    ) -> "OrgDetector":
        """Fit preprocessor + detector on BENIGN train, and calibrate tau_i + ECDF on BENIGN val."""
        self._detector.fit(X_train, X_val)
        return self

    def score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute raw anomaly score s(x) for each row (higher = more anomalous)."""
        return self._detector.score(X)

    def calibrate_scores(self, scores: np.ndarray) -> np.ndarray:
        """Map raw scores to rank-based ECDF probabilities q_i(s) in [0, 1] (Kriegel et al. 2011)."""
        return self._detector.calibrate_scores(scores)

    def score_calibrated(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute ECDF-calibrated anomaly scores q_i(s(x)) in [0, 1]."""
        return self._detector.score_calibrated(X)

    def predict_alerts(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute unsuppressed local binary alerts a_w = I(s(x_w) > tau_i)."""
        return self._detector.predict_alerts(X)

    def alerts_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Compute unsuppressed local binary alerts a_w = I(s(x_w) > tau_i) from precomputed scores."""
        return self._detector.alerts_from_scores(scores)


__all__ = [
    "BaseOrgDetector",
    "IsolationForestDetector",
    "MaskedAutoencoderDetector",
    "OrgDetector",
    "PCASPEDetector",
    "SparseAutoencoderDetector",
    "create_detector",
    "normalize_detector_kind",
]
