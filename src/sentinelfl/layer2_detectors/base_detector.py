"""Base class and shared ECDF calibration for Layer 2 per-organisation detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from sentinelfl.features import FeaturePreprocessor


class BaseOrgDetector(ABC):
    """Abstract base class for heterogeneous per-organisation anomaly detectors.

    Fits FeaturePreprocessor and the underlying detector strictly on `train` (BENIGN only),
    then calibrates the local alert threshold tau_i and rank-based ECDF score calibrator
    q_i(s) in [0, 1] (Kriegel et al. 2011) strictly on `val` (BENIGN only).
    Local alerts a_w = I(s(x_w) > tau_i) are never suppressed.
    """

    kind: str = "base"

    def __init__(
        self,
        target_fpr: float = 0.015,
        std_floor: float = 1e-6,
        apply_log1p: bool = True,
        random_state: int = 42,
        org_id: str | None = None,
    ) -> None:
        if not (0.0 < target_fpr < 1.0):
            raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
        self.target_fpr = float(target_fpr)
        self.std_floor = float(std_floor)
        self.apply_log1p = bool(apply_log1p)
        self.random_state = int(random_state)
        self.org_id = org_id

        self.preprocessor: FeaturePreprocessor | None = None
        self.model_: object | None = None
        self.threshold_: float | None = None
        self.val_scores_sorted_: np.ndarray | None = None

    def _check_fitted(self) -> None:
        if (
            self.preprocessor is None
            or self.model_ is None
            or self.threshold_ is None
            or self.val_scores_sorted_ is None
        ):
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted before scoring or predicting"
            )

    @abstractmethod
    def _fit_model(self, X_train_scaled: np.ndarray) -> None:
        """Fit the underlying detector model on preprocessed BENIGN training features."""

    @abstractmethod
    def _raw_score_preprocessed(self, X_scaled: np.ndarray) -> np.ndarray:
        """Compute raw anomaly scores (higher = more anomalous) on preprocessed features."""

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
    ) -> "BaseOrgDetector":
        """Fit preprocessor + detector on BENIGN train, and calibrate tau_i + ECDF on BENIGN val."""
        self.preprocessor = FeaturePreprocessor(
            std_floor=self.std_floor,
            apply_log1p=self.apply_log1p,
        )
        X_train_scaled = self.preprocessor.fit_transform(X_train)
        if X_train_scaled.shape[0] == 0:
            raise ValueError(f"Cannot fit {self.__class__.__name__} on empty X_train")

        self._fit_model(X_train_scaled)

        X_val_scaled = self.preprocessor.transform(X_val)
        if X_val_scaled.shape[0] == 0:
            raise ValueError(f"Cannot calibrate {self.__class__.__name__} on empty X_val")

        val_scores = self._raw_score_preprocessed(X_val_scaled)
        self.threshold_ = float(np.quantile(val_scores, 1.0 - self.target_fpr))
        self.val_scores_sorted_ = np.sort(val_scores.astype(np.float64, copy=True))
        return self

    def score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute raw anomaly score s(x) for each row (higher = more anomalous)."""
        self._check_fitted()
        assert self.preprocessor is not None
        X_scaled = self.preprocessor.transform(X)
        return self._raw_score_preprocessed(X_scaled)

    def calibrate_scores(self, scores: np.ndarray) -> np.ndarray:
        """Map raw scores to rank-based ECDF probabilities q_i(s) in [0, 1] (Kriegel et al. 2011)."""
        self._check_fitted()
        assert self.val_scores_sorted_ is not None
        scores_arr = np.asarray(scores, dtype=np.float64)
        ranks = np.searchsorted(self.val_scores_sorted_, scores_arr, side="right")
        return (ranks / float(len(self.val_scores_sorted_))).astype(np.float64, copy=False)

    def score_calibrated(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute ECDF-calibrated anomaly scores q_i(s(x)) in [0, 1]."""
        return self.calibrate_scores(self.score(X))

    def predict_alerts(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute unsuppressed local binary alerts a_w = I(s(x_w) > tau_i)."""
        self._check_fitted()
        assert self.threshold_ is not None
        return self.score(X) > self.threshold_

    def alerts_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Compute unsuppressed local binary alerts a_w = I(s(x_w) > tau_i) from precomputed scores."""
        self._check_fitted()
        assert self.threshold_ is not None
        return np.asarray(scores, dtype=np.float64) > self.threshold_
