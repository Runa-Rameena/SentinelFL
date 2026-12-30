"""Layer 2 heterogeneous per-organisation anomaly detectors and factory."""

from __future__ import annotations

from typing import Any

from sentinelfl.layer2_detectors.base_detector import BaseOrgDetector
from sentinelfl.layer2_detectors.isolation_forest import IsolationForestDetector
from sentinelfl.layer2_detectors.masked_ae import MaskedAutoencoderDetector
from sentinelfl.layer2_detectors.pca_spe import PCASPEDetector
from sentinelfl.layer2_detectors.sparse_ae import SparseAutoencoderDetector

_KIND_ALIASES: dict[str, str] = {
    "if": "if",
    "isolation_forest": "if",
    "pca": "pca",
    "pca_spe": "pca",
    "sparse_ae": "sparse_ae",
    "sparse_autoencoder": "sparse_ae",
    "masked_ae": "masked_ae",
    "masked_autoencoder": "masked_ae",
}


def normalize_detector_kind(kind: str) -> str:
    """Normalize detector kind string to canonical 'if', 'pca', 'sparse_ae', or 'masked_ae'."""
    key = kind.strip().lower()
    if key not in _KIND_ALIASES:
        raise ValueError(
            f"Unsupported detector kind {kind!r}; expected one of "
            "'if'/'isolation_forest', 'pca'/'pca_spe', 'sparse_ae', or 'masked_ae'."
        )
    return _KIND_ALIASES[key]


def create_detector(kind: str, **kwargs: Any) -> BaseOrgDetector:
    """Instantiate a Layer 2 detector for the requested canonical kind."""
    canonical = normalize_detector_kind(kind)
    common_kwargs = {
        k: kwargs[k]
        for k in ("target_fpr", "std_floor", "apply_log1p", "random_state", "org_id")
        if k in kwargs
    }

    if canonical == "if":
        if "n_estimators" in kwargs:
            common_kwargs["n_estimators"] = kwargs["n_estimators"]
        if "max_samples" in kwargs:
            common_kwargs["max_samples"] = kwargs["max_samples"]
        return IsolationForestDetector(**common_kwargs)

    if canonical == "pca":
        if "n_components" in kwargs:
            common_kwargs["n_components"] = kwargs["n_components"]
        return PCASPEDetector(**common_kwargs)

    if canonical == "sparse_ae":
        for key in ("hidden_dim", "l1_lambda", "epochs", "batch_size", "lr"):
            if key in kwargs:
                common_kwargs[key] = kwargs[key]
        return SparseAutoencoderDetector(**common_kwargs)

    for key in ("hidden_dim", "p_mask", "epochs", "batch_size", "lr"):
        if key in kwargs:
            common_kwargs[key] = kwargs[key]
    return MaskedAutoencoderDetector(**common_kwargs)


__all__ = [
    "BaseOrgDetector",
    "IsolationForestDetector",
    "MaskedAutoencoderDetector",
    "PCASPEDetector",
    "SparseAutoencoderDetector",
    "create_detector",
    "normalize_detector_kind",
]
