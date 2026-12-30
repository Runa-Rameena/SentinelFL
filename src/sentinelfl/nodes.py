"""Backward-compatible facade for Layer 7 multi-node HTTP network."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

# Ensure `src/` is importable when invoked directly as `python -m sentinelfl.nodes` or script.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from sentinelfl.layer1_data.non_iid_partitioner import ORG_IDS  # noqa: E402
from sentinelfl.layer7_network import (  # noqa: E402
    BENCHMARK_CSV_PATH,
    COORDINATOR_PORT,
    DETECTOR_LABELS,
    DETECTOR_SHORT,
    ORG_DETECTOR_MAP,
    ORG_DISPLAY_NAMES,
    ORG_PORTS,
    REPO_ROOT,
    WEB_DIR,
    CoordinatorRuntime,
    CoordinatorStepRequest,
    DPReportPayload,
    OrgNodeRuntime,
    RunEpochRequest,
    create_coordinator_app,
    create_org_app,
    get_org_detector_map,
)

__all__ = [
    "BENCHMARK_CSV_PATH",
    "COORDINATOR_PORT",
    "DETECTOR_LABELS",
    "DETECTOR_SHORT",
    "ORG_DETECTOR_MAP",
    "ORG_DISPLAY_NAMES",
    "ORG_PORTS",
    "REPO_ROOT",
    "WEB_DIR",
    "CoordinatorRuntime",
    "CoordinatorStepRequest",
    "DPReportPayload",
    "OrgNodeRuntime",
    "RunEpochRequest",
    "create_coordinator_app",
    "create_org_app",
    "get_org_detector_map",
]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run a single SentinelFL HTTP node.")
    parser.add_argument(
        "--role",
        required=True,
        choices=["coordinator", *ORG_IDS],
        help="Node role: 'coordinator' or 'org_1'..'org_5'",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--coordinator-url", default=f"http://localhost:{COORDINATOR_PORT}")
    args = parser.parse_args()

    if args.role == "coordinator":
        port = COORDINATOR_PORT if args.port is None else args.port
        app = create_coordinator_app()
    else:
        port = ORG_PORTS[args.role] if args.port is None else args.port
        app = create_org_app(
            org_id=args.role,
            port=port,
            coordinator_url=args.coordinator_url,
        )

    uvicorn.run(app, host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    _main()
