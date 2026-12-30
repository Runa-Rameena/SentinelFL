"""Layer 1 (Data Schema): Canonical CICIoT2023 feature definitions and 8-group behavioural mapping.

What it does:
    Defines the 39 raw CICIoT2023 flow feature names (`RAW_FEATURE_NAMES`), the
    heavy-tailed feature subset (`LOG1P_FEATURES`), and the mutually-exclusive,
    collectively-exhaustive 8-group behavioural partition (`FEATURE_GROUPS`,
    `GROUP_NAMES`, `GROUP_INDICES`).

Why it exists:
    Decouples the domain-specific feature schema from preprocessing and
    partitioning logic so every downstream layer (Layer 2 detectors, Layer 3
    ECDF profiling, Layer 7 network telemetry) shares a single validated
    source of truth for feature ordering and 8-dimensional group coordinates.
"""

from __future__ import annotations

LABEL_COLUMN: str = "Label"

RAW_FEATURE_NAMES: tuple[str, ...] = (
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance",
)

# Mutually-exclusive, collectively-exhaustive 8-group mapping covering all 39 features.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Rate": ("Rate",),
    "Packet Size": ("Header_Length", "Tot sum", "Min", "Max", "AVG", "Tot size"),
    "Timing": ("Time_To_Live", "IAT"),
    "TCP Flags": (
        "fin_flag_number",
        "syn_flag_number",
        "rst_flag_number",
        "psh_flag_number",
        "ack_flag_number",
        "ece_flag_number",
        "cwr_flag_number",
    ),
    "Flag Counts": ("ack_count", "syn_count", "fin_count", "rst_count"),
    "Network/Transport Protocol": (
        "Protocol Type",
        "TCP",
        "UDP",
        "ARP",
        "ICMP",
        "IGMP",
        "IPv",
        "LLC",
    ),
    "Application Protocol": (
        "HTTP",
        "HTTPS",
        "DNS",
        "Telnet",
        "SMTP",
        "SSH",
        "IRC",
        "DHCP",
    ),
    "Aggregate/Correlation Stats": ("Std", "Number", "Variance"),
}

GROUP_NAMES: tuple[str, ...] = tuple(FEATURE_GROUPS.keys())

FEATURE_TO_GROUP: dict[str, str] = {
    feat: group for group, feats in FEATURE_GROUPS.items() for feat in feats
}

_FEATURE_INDEX: dict[str, int] = {feat: idx for idx, feat in enumerate(RAW_FEATURE_NAMES)}

GROUP_INDICES: dict[str, tuple[int, ...]] = {
    group: tuple(_FEATURE_INDEX[feat] for feat in feats)
    for group, feats in FEATURE_GROUPS.items()
}

# Heavy-tailed non-negative features compressed with log1p(max(x, 0)).
LOG1P_FEATURES: tuple[str, ...] = (
    "Header_Length",
    "Rate",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance",
)

_LOG1P_INDICES: tuple[int, ...] = tuple(_FEATURE_INDEX[f] for f in LOG1P_FEATURES)


def validate_feature_groups() -> None:
    """Verify that FEATURE_GROUPS is an exact 8-group partition of RAW_FEATURE_NAMES."""
    if len(FEATURE_GROUPS) != 8:
        raise ValueError(f"Expected 8 feature groups, got {len(FEATURE_GROUPS)}")

    seen: list[str] = []
    for group, feats in FEATURE_GROUPS.items():
        if not feats:
            raise ValueError(f"Feature group {group!r} is empty")
        seen.extend(feats)

    if len(seen) != len(set(seen)):
        raise ValueError("Duplicate feature found across FEATURE_GROUPS")

    if set(seen) != set(RAW_FEATURE_NAMES):
        missing = set(RAW_FEATURE_NAMES) - set(seen)
        extra = set(seen) - set(RAW_FEATURE_NAMES)
        raise ValueError(f"Feature mismatch: missing={missing}, extra={extra}")


validate_feature_groups()
