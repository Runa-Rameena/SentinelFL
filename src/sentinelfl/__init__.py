"""SentinelFL: Privacy-preserving collaborative anomaly detection across heterogeneous IoT networks."""

from sentinelfl.detectors import OrgDetector, normalize_detector_kind
from sentinelfl.features import (
    FEATURE_GROUPS,
    FEATURE_TO_GROUP,
    GROUP_INDICES,
    GROUP_NAMES,
    LABEL_COLUMN,
    LOG1P_FEATURES,
    RAW_FEATURE_NAMES,
    FeaturePreprocessor,
    clean_features,
    validate_feature_groups,
)
from sentinelfl.profiler import UnifiedECDFProfiler

__all__ = [
    "FEATURE_GROUPS",
    "FEATURE_TO_GROUP",
    "GROUP_INDICES",
    "GROUP_NAMES",
    "LABEL_COLUMN",
    "LOG1P_FEATURES",
    "RAW_FEATURE_NAMES",
    "FeaturePreprocessor",
    "OrgDetector",
    "UnifiedECDFProfiler",
    "clean_features",
    "normalize_detector_kind",
    "validate_feature_groups",
]
