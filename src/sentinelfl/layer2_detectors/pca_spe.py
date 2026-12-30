"""PCA Squared Prediction Error (SPE) local anomaly detector for Layer 2."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from sentinelfl.layer2_detectors.base_detector import BaseOrgDetector


class PCASPEDetector(BaseOrgDetector):
    """PCA-SPE reconstruction error detector: ||(I - V_k V_k^T) x_tilde||_2^2."""

    kind: str = "pca"

    def __init__(
        self,
        target_fpr: float = 0.015,
        n_components: int | float = 0.95,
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
        self.n_components = n_components
        self.pca_mean_: np.ndarray | None = None
        self.pca_components_: np.ndarray | None = None

    def _fit_model(self, X_train_scaled: np.ndarray) -> None:
        n_features = X_train_scaled.shape[1]
        pca = PCA(
            n_components=self.n_components,
            svd_solver="full",
            random_state=self.random_state,
        )
        pca.fit(X_train_scaled.astype(np.float64, copy=False))
        k = int(pca.n_components_)
        if n_features > 1 and k >= n_features:
            k = n_features - 1
        self.model_ = pca
        self.pca_mean_ = pca.mean_.astype(np.float64, copy=True)
        self.pca_components_ = pca.components_[:k].astype(np.float64, copy=True)

    def _raw_score_preprocessed(self, X_scaled: np.ndarray) -> np.ndarray:
        assert self.pca_mean_ is not None and self.pca_components_ is not None
        centered = X_scaled.astype(np.float64, copy=False) - self.pca_mean_
        proj = (centered @ self.pca_components_.T) @ self.pca_components_
        residual = centered - proj
        return np.sum(residual * residual, axis=1, dtype=np.float64)
