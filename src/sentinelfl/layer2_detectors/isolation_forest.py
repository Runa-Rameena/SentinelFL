"""Isolation Forest local anomaly detector for Layer 2."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from sentinelfl.layer2_detectors.base_detector import BaseOrgDetector


class IsolationForestDetector(BaseOrgDetector):
    """Isolation Forest per-organisation anomaly detector."""

    kind: str = "if"

    def __init__(
        self,
        target_fpr: float = 0.015,
        n_estimators: int = 100,
        max_samples: int | float | str = 256,
        std_floor: float = 1e-6,
        apply_log1p: bool = True,
        random_state: int = 42,
        org_id: str | None = None,
    ) -> None:
        super().__init__(
            target_fpr=target_fpr,
            std_floor=std_floor,
            apply_log1p=apply_log1p,
            random_state=random_state,
            org_id=org_id,
        )
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples

    def _fit_model(self, X_train_scaled: np.ndarray) -> None:
        max_samples = self.max_samples
        if isinstance(max_samples, int) and max_samples > X_train_scaled.shape[0]:
            max_samples = X_train_scaled.shape[0]
        model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=self.random_state,
            n_jobs=1,
        )
        model.fit(X_train_scaled)
        self.model_ = model

    def _raw_score_preprocessed(self, X_scaled: np.ndarray) -> np.ndarray:
        assert isinstance(self.model_, IsolationForest)
        # IsolationForest.score_samples returns negative anomaly scores (lower = more anomalous).
        # Negate so higher values consistently indicate stronger anomalies.
        return (-self.model_.score_samples(X_scaled)).astype(np.float64, copy=False)
