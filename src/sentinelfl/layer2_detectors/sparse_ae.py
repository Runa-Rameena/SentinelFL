"""Sparse Autoencoder local anomaly detector using PyTorch CPU."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from sentinelfl.layer2_detectors.base_detector import BaseOrgDetector


class _SparseAEModule(nn.Module):
    """Symmetric single-hidden-layer autoencoder with ReLU bottleneck."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        recon = self.decoder(hidden)
        return recon, hidden


class SparseAutoencoderDetector(BaseOrgDetector):
    """Sparse Autoencoder anomaly detector (MSE + L1 sparsity on hidden activations)."""

    kind: str = "sparse_ae"

    def __init__(
        self,
        target_fpr: float = 0.015,
        hidden_dim: int = 16,
        l1_lambda: float = 1e-3,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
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
        self.hidden_dim = int(hidden_dim)
        self.l1_lambda = float(l1_lambda)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)

    def _fit_model(self, X_train_scaled: np.ndarray) -> None:
        torch.manual_seed(self.random_state)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.random_state)

        n_samples, input_dim = X_train_scaled.shape
        model = _SparseAEModule(input_dim=input_dim, hidden_dim=self.hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        x_tensor = torch.from_numpy(
            np.ascontiguousarray(X_train_scaled, dtype=np.float32)
        )

        model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                batch = x_tensor[idx]
                optimizer.zero_grad(set_to_none=True)
                recon, hidden = model(batch)
                mse_loss = torch.mean((recon - batch) ** 2)
                l1_loss = torch.mean(torch.abs(hidden))
                loss = mse_loss + self.l1_lambda * l1_loss
                loss.backward()
                optimizer.step()

        model.eval()
        self.model_ = model

    def _raw_score_preprocessed(self, X_scaled: np.ndarray) -> np.ndarray:
        assert isinstance(self.model_, _SparseAEModule)
        x_tensor = torch.from_numpy(np.ascontiguousarray(X_scaled, dtype=np.float32))
        self.model_.eval()
        with torch.no_grad():
            recon, _ = self.model_(x_tensor)
            mse_per_sample = torch.mean((recon - x_tensor) ** 2, dim=1)
        return mse_per_sample.cpu().numpy().astype(np.float64, copy=False)
