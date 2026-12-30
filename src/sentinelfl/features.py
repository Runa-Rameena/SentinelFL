"""Backward-compatible facade for Layer 1 schema and preprocessing."""

from sentinelfl.layer1_data.preprocessing import (
    FeaturePreprocessor,
    _to_float32_array,
    clean_features,
)
from sentinelfl.layer1_data.schema import (
    FEATURE_GROUPS,
    FEATURE_TO_GROUP,
    GROUP_INDICES,
    GROUP_NAMES,
    LABEL_COLUMN,
    LOG1P_FEATURES,
    RAW_FEATURE_NAMES,
    _FEATURE_INDEX,
    _LOG1P_INDICES,
    validate_feature_groups,
)

__all__ = [
    "FEATURE_GROUPS",
    "FEATURE_TO_GROUP",
    "GROUP_INDICES",
    "GROUP_NAMES",
    "LABEL_COLUMN",
    "LOG1P_FEATURES",
    "RAW_FEATURE_NAMES",
    "FeaturePreprocessor",
    "clean_features",
    "validate_feature_groups",
]
