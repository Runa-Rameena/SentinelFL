"""Launch the 6-node SentinelFL HTTP network (1 Coordinator + 5 IoT Org Nodes).

Usage:
    python run_network.py
    ORG_DETECTOR_MAP='{"org_1":"if","org_2":"pca","org_3":"sparse_ae","org_4":"masked_ae","org_5":"if"}' python run_network.py
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentinelfl.layer7_network.org_node_service import (  # noqa: E402
    COORDINATOR_PORT,
    DETECTOR_LABELS,
    ORG_DISPLAY_NAMES,
    ORG_PORTS,
    get_org_detector_map,
)


def build_node_specs(
    detector_map: dict[str, str] | None = None,
    coordinator_port: int | None = None,
) -> list[tuple[str, int, str]]:
    """Build (role, port, human_label) specs using the configured 4-model detector mix."""
    resolved = get_org_detector_map(detector_map)
    coord_p = COORDINATOR_PORT if coordinator_port is None else int(coordinator_port)
    specs: list[tuple[str, int, str]] = [
        ("coordinator", coord_p, "Central Coordinator"),
    ]
    for org_id, port in ORG_PORTS.items():
        det_label = DETECTOR_LABELS[resolved[org_id]]
        display = ORG_DISPLAY_NAMES[org_id].replace(")", f" - {det_label})")
        specs.append((org_id, port, display))
    return specs


NODE_SPECS: list[tuple[str, int, str]] = build_node_specs()


def _build_child_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src_str = str(SRC_DIR)
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
    return env


def _wait_for_ready(
    procs: dict[str, subprocess.Popen[Any]],
    node_specs: list[tuple[str, int, str]],
    timeout_s: float = 60.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    ready_ports: set[int] = set()

    with httpx.Client(timeout=1.5) as client:
        while time.monotonic() < deadline:
            for role, proc in procs.items():
                code = proc.poll()
                if code is not None:
                    print(f"[run_network] ERROR: {role} exited early with code {code}", flush=True)
                    return False

            for _role, port, _label in node_specs:
                if port in ready_ports:
                    continue
                try:
                    resp = client.get(f"http://127.0.0.1:{port}/api/state")
                    if resp.status_code == 200:
                        ready_ports.add(port)
                except httpx.HTTPError:
                    pass

            if len(ready_ports) == len(node_specs):
                return True
            time.sleep(0.4)

    return False


def _shutdown_all(procs: dict[str, subprocess.Popen[Any]]) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            proc.terminate()

    deadline = time.monotonic() + 5.0
    for proc in procs.values():
        remaining = max(0.1, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main() -> int:
    env = _build_child_env()
    coord_port = int(os.environ.get("PORT", str(COORDINATOR_PORT)))
    coord_host = os.environ.get(
        "COORDINATOR_HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    )
    node_specs = build_node_specs(coordinator_port=coord_port)
    procs: dict[str, subprocess.Popen[Any]] = {}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    print("[run_network] Starting SentinelFL 6-node HTTP network...", flush=True)
    try:
        for role, port, _label in node_specs:
            host = coord_host if role == "coordinator" else "127.0.0.1"
            cmd = [
                sys.executable,
                "-m",
                "sentinelfl.nodes",
                "--role",
                role,
                "--host",
                host,
                "--port",
                str(port),
                "--coordinator-url",
                f"http://127.0.0.1:{coord_port}",
            ]
            procs[role] = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env)

        if not _wait_for_ready(procs, node_specs=node_specs, timeout_s=120.0):
            print("[run_network] Failed to start all 6 nodes within timeout.", flush=True)
            _shutdown_all(procs)
            return 1

        print("\n=== SentinelFL 6-Node Network Online ===", flush=True)
        for _role, port, label in node_specs:
            print(f"  http://localhost:{port:<5d} -> {label}", flush=True)
        print("Press Ctrl+C to shut down all 6 nodes.\n", flush=True)

        while True:
            for role, proc in procs.items():
                code = proc.poll()
                if code is not None:
                    print(f"[run_network] Node {role} exited unexpectedly (code={code}).", flush=True)
                    _shutdown_all(procs)
                    return 1
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[run_network] Shutting down all 6 nodes...", flush=True)
        _shutdown_all(procs)
        print("[run_network] All nodes stopped cleanly.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
