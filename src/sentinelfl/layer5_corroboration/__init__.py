"""Layer 5: Similarity gating, k-clique corroboration, and baseline evaluators."""

from sentinelfl.layer5_corroboration.baselines import (
    BASELINE_NAMES,
    CentralCoordinator,
    CoordinationDecision,
)
from sentinelfl.layer5_corroboration.clique_detector import (
    find_k_clique_nodes,
    max_clique_size,
)
from sentinelfl.layer5_corroboration.similarity import (
    DEFAULT_CALIBRATION_QUANTILE,
    DEFAULT_M_MIN,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_SIM_THRESHOLD,
    calibrate_from_raw_benign,
    calibrate_threshold,
    filter_reporting_orgs,
    pairwise_profile_similarity,
)

__all__ = [
    "BASELINE_NAMES",
    "DEFAULT_CALIBRATION_QUANTILE",
    "DEFAULT_M_MIN",
    "DEFAULT_SCORE_THRESHOLD",
    "DEFAULT_SIM_THRESHOLD",
    "CentralCoordinator",
    "CoordinationDecision",
    "calibrate_from_raw_benign",
    "calibrate_threshold",
    "filter_reporting_orgs",
    "find_k_clique_nodes",
    "max_clique_size",
    "pairwise_profile_similarity",
]
