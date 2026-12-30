"""Layer 7 (Org Node Service): Local FastAPI service (:8001..8005) for IoT organisations.

What it does:
    Runs an independent HTTP node per organisation (`org_1`..`org_5`) that fits
    its local heterogeneous Layer 2 detector (`if`, `pca`, `sparse_ae`, or
    `masked_ae`) and Layer 3 `UnifiedECDFProfiler` on local benign splits,
    evaluates local epochs, privatizes summaries via Layer 4 `DPMechanism`, and
    posts ONLY the 9D DP release (plus baseline comparison vectors) to the
    Central Coordinator.

Why it exists:
    Enforces physical process/network isolation of raw CICIoT2023 flow records:
    each organisation retains all raw flows in-memory locally and never exposes
    unprivatized flow data over HTTP.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from sentinelfl.layer1_data.epoch_stream import OrgEpoch, SCENARIO_NAMES, build_epoch_stream
from sentinelfl.layer1_data.non_iid_partitioner import (
    ORG_IDS,
    load_sample_dataset,
    partition_benign_non_iid,
)
from sentinelfl.layer1_data.schema import GROUP_NAMES
from sentinelfl.layer2_detectors import (
    BaseOrgDetector,
    create_detector,
    normalize_detector_kind,
)
from sentinelfl.layer3_profiling.ecdf_tail_profiler import UnifiedECDFProfiler
from sentinelfl.layer4_privacy.gaussian_dp import (
    DEFAULT_DELTA,
    PROFILE_DIM,
    SENSITIVITY_L2,
    DPMechanism,
)
from sentinelfl.layer5_corroboration.similarity import DEFAULT_M_MIN

COORDINATOR_PORT: int = 8000
ORG_PORTS: dict[str, int] = {
    "org_1": 8001,
    "org_2": 8002,
    "org_3": 8003,
    "org_4": 8004,
    "org_5": 8005,
}
ORG_DISPLAY_NAMES: dict[str, str] = {
    "org_1": "IoT Network 1 (Org A)",
    "org_2": "IoT Network 2 (Org B)",
    "org_3": "IoT Network 3 (Org C)",
    "org_4": "IoT Network 4 (Org D)",
    "org_5": "IoT Network 5 (Org E)",
}
ORG_DETECTOR_MAP: dict[str, str] = {
    "org_1": "if",
    "org_2": "pca",
    "org_3": "sparse_ae",
    "org_4": "masked_ae",
    "org_5": "if",
}
DETECTOR_LABELS: dict[str, str] = {
    "if": "Isolation Forest",
    "isolation_forest": "Isolation Forest",
    "pca": "PCA-SPE",
    "pca_spe": "PCA-SPE",
    "sparse_ae": "Sparse Autoencoder",
    "sparse_autoencoder": "Sparse Autoencoder",
    "masked_ae": "Masked Autoencoder",
    "masked_autoencoder": "Masked Autoencoder",
}
DETECTOR_SHORT: dict[str, str] = {
    "if": "IF",
    "isolation_forest": "IF",
    "pca": "PCA-SPE",
    "pca_spe": "PCA-SPE",
    "sparse_ae": "Sparse-AE",
    "sparse_autoencoder": "Sparse-AE",
    "masked_ae": "Masked-AE",
    "masked_autoencoder": "Masked-AE",
}

WEB_DIR: Path = Path(__file__).resolve().parents[1] / "web"
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
BENCHMARK_CSV_PATH: Path = REPO_ROOT / "results" / "baseline_comparison.csv"


def get_org_detector_map(override: dict[str, str] | None = None) -> dict[str, str]:
    """Resolve the 5-org detector assignment from override, env var, or default 4-model mix."""
    resolved = dict(ORG_DETECTOR_MAP)
    raw_env = os.environ.get("ORG_DETECTOR_MAP", "").strip()
    if raw_env:
        if raw_env.startswith("{"):
            parsed = json.loads(raw_env)
            for org_id, kind in parsed.items():
                if org_id in resolved:
                    resolved[org_id] = normalize_detector_kind(str(kind))
        else:
            for item in raw_env.split(","):
                if ":" in item:
                    org_id, kind = item.split(":", 1)
                    org_id = org_id.strip()
                    if org_id in resolved:
                        resolved[org_id] = normalize_detector_kind(kind.strip())
    if override:
        for org_id, kind in override.items():
            if org_id in resolved:
                resolved[org_id] = normalize_detector_kind(kind)
    return resolved


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_epsilon(val: Any) -> float:
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("inf", "infinity", "∞"):
            return float("inf")
        return float(s)
    if val is None:
        return 2.0
    return float(val)


def _format_epsilon(eps: float) -> float | str:
    return "inf" if math.isinf(eps) else float(eps)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _infer_protocol(row: np.ndarray) -> str:
    """Infer human-readable protocol label from CICIoT2023 39-feature row."""
    if row[16] > 0.5:
        return "HTTPS"
    if row[15] > 0.5:
        return "HTTP"
    if row[17] > 0.5:
        return "DNS"
    if row[25] > 0.5:
        return "ARP"
    if row[26] > 0.5:
        return "ICMP"
    if row[22] > 0.5:
        return "TCP"
    if row[23] > 0.5:
        return "UDP"
    proto_num = int(round(float(row[1])))
    return {6: "TCP", 17: "UDP", 1: "ICMP"}.get(proto_num, f"P{proto_num}")


def _load_html_or_placeholder(filename: str, title: str, api_hint: str) -> str:
    path = WEB_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body style='background:#0b1120;color:#e2e8f0;font-family:sans-serif;padding:2rem'>"
        f"<h1>{title}</h1><p>UI file <code>{filename}</code> not yet created.</p>"
        f"<p>Inspect live JSON at <a style='color:#38bdf8' href='{api_hint}'>{api_hint}</a>.</p>"
        f"</body></html>"
    )


class RunEpochRequest(BaseModel):
    scenario: str = "B_shared_attack"
    epoch_idx: int = 0
    epsilon: float | str = 2.0
    k: int = 3
    m_min: float = DEFAULT_M_MIN
    seed: int = 42


class DPReportPayload(BaseModel):
    org_id: str
    epoch_idx: int
    global_epoch_id: int
    scenario: str
    epsilon: float | str
    sigma: float
    dp_vector_9d: list[float] = Field(..., min_length=9, max_length=9)
    dp_bytes: int = 72
    score_vector_2d: list[float] = Field(..., min_length=2, max_length=2)
    binary_vector_1d: list[float] = Field(..., min_length=1, max_length=1)


class OrgNodeRuntime:
    """In-memory local state for a single IoT organisation node."""

    def __init__(
        self,
        org_id: str,
        port: int,
        coordinator_url: str = f"http://localhost:{COORDINATOR_PORT}",
        seed: int = 42,
        epoch_size: int = 200,
        epochs_per_scenario: int = 4,
        detector_kind: str | None = None,
    ) -> None:
        if org_id not in ORG_IDS:
            raise ValueError(f"Unknown org_id: {org_id!r}")
        self.org_id = org_id
        self.org_idx = ORG_IDS.index(org_id)
        self.port = int(port)
        self.coordinator_url = coordinator_url.rstrip("/")
        self.seed = int(seed)
        self.epoch_size = int(epoch_size)
        self.epochs_per_scenario = int(epochs_per_scenario)

        resolved_kind = detector_kind or get_org_detector_map()[org_id]
        self.detector_full = normalize_detector_kind(resolved_kind)
        self.detector_label = DETECTOR_LABELS[self.detector_full]
        self.detector_short = DETECTOR_SHORT[self.detector_full]
        self.display_name = ORG_DISPLAY_NAMES[org_id]

        self.detector: BaseOrgDetector | None = None
        self.profiler: UnifiedECDFProfiler | None = None
        self.local_epochs: dict[str, list[OrgEpoch]] = {}
        self.ready = False

        self.state: dict[str, Any] = self._empty_state()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "name": self.display_name,
            "display_name": self.display_name,
            "port": self.port,
            "coordinator_url": self.coordinator_url,
            "detector": self.detector_label,
            "detector_label": self.detector_label,
            "detector_short": self.detector_short,
            "detector_full": self.detector_full,
            "initialized": False,
            "epoch": 0,
            "epoch_idx": 0,
            "scenario": None,
            "epsilon": 2.0,
            "sigma": 0.0,
            "raw_alerts": 0,
            "total_flows": 0,
            "flow_count": 0,
            "noisy_count": 0.0,
            "dp_bytes": 72,
            "group_names": list(GROUP_NAMES),
            "raw_profile": [0.0] * PROFILE_DIM,
            "dp_profile": [0.0] * PROFILE_DIM,
            "dp_vector_9d": [0.0] * (PROFILE_DIM + 1),
            "dp_packet_9d": [0.0] * (PROFILE_DIM + 1),
            "recent_flows": [],
            "flows": [],
            "last_updated": None,
        }

    def initialize(self) -> None:
        if self.ready:
            return
        df = load_sample_dataset()
        dataset = partition_benign_non_iid(df=df, seed=self.seed, use_cache=True)
        train_df = dataset.get_org_split(self.org_id, "train")
        val_df = dataset.get_org_split(self.org_id, "val")

        detector = create_detector(
            kind=self.detector_full,
            target_fpr=0.015,
            random_state=self.seed + self.org_idx,
            org_id=self.org_id,
        )
        detector.fit(train_df, val_df)

        profiler = UnifiedECDFProfiler(preprocessor=detector.preprocessor)
        profiler.fit(train_df)

        stream = build_epoch_stream(
            dataset=dataset,
            seed=self.seed,
            epoch_size=self.epoch_size,
            epochs_per_scenario=self.epochs_per_scenario,
        )
        # Keep ONLY this organisation's raw CICIoT2023 epoch flows strictly in-memory locally.
        self.local_epochs = {s: [] for s in SCENARIO_NAMES}
        for ep in stream:
            self.local_epochs[ep.scenario].append(ep.orgs[self.org_id])

        self.detector = detector
        self.profiler = profiler
        self.ready = True

    def reset(self) -> dict[str, Any]:
        self.state = self._empty_state()
        return self.state

    def run_local_epoch(self, req: RunEpochRequest) -> tuple[dict[str, Any], DPReportPayload]:
        self.initialize()
        assert self.detector is not None and self.profiler is not None

        if req.scenario not in self.local_epochs:
            raise HTTPException(status_code=400, detail=f"Unknown scenario: {req.scenario}")

        ep_list = self.local_epochs[req.scenario]
        idx = int(req.epoch_idx) % len(ep_list)
        org_epoch = ep_list[idx]

        eps_val = _parse_epsilon(req.epsilon)
        raw_scores = self.detector.score(org_epoch.X)
        alerts = self.detector.alerts_from_scores(raw_scores)
        cal_scores = self.detector.calibrate_scores(raw_scores)
        profiles = self.profiler.transform(org_epoch.X)

        rng_dp = np.random.default_rng(
            int(req.seed) + org_epoch.epoch_id * 37 + int(req.k) * 7 + self.org_idx
        )
        dp_prof_mech = DPMechanism(
            epsilon=eps_val, delta=DEFAULT_DELTA, sensitivity=SENSITIVITY_L2, seed=req.seed
        )
        dp_score_mech = DPMechanism(
            epsilon=eps_val, delta=DEFAULT_DELTA, sensitivity=SENSITIVITY_L2, seed=req.seed
        )
        dp_bin_mech = DPMechanism(
            epsilon=eps_val, delta=DEFAULT_DELTA, sensitivity=1.0, seed=req.seed
        )

        prof_rel = dp_prof_mech.release_epoch(alerts=alerts, profiles=profiles, rng=rng_dp)
        score_rel = dp_score_mech.release_score_epoch(
            alerts=alerts, calibrated_scores=cal_scores, rng=rng_dp
        )
        bin_rel = dp_bin_mech.release_binary_epoch(alerts=alerts, rng=rng_dp)

        raw_alert_count = int(np.sum(alerts))
        raw_profile_sum = (
            np.sum(profiles[alerts.astype(bool)], axis=0)
            if raw_alert_count > 0
            else np.zeros(PROFILE_DIM, dtype=np.float64)
        )
        m_min = float(req.m_min)
        raw_norm_prof = raw_profile_sum / max(float(raw_alert_count), m_min)
        dp_norm_prof = prof_rel.noisy_profile_sum / max(float(prof_rel.noisy_count), m_min)

        # Latest 15 local flows (kept strictly local on this org node)
        n_flows = int(org_epoch.X.shape[0])
        start_i = max(0, n_flows - 15)
        recent_flows: list[dict[str, Any]] = []
        for i in range(n_flows - 1, start_i - 1, -1):
            row = org_epoch.X[i]
            recent_flows.append(
                {
                    "id": i,
                    "flow_idx": i,
                    "protocol": _infer_protocol(row),
                    "rate": round(float(row[3]), 2),
                    "pkt_size": round(float(row[33]), 2),
                    "ttl": round(float(row[2]), 1),
                    "iat": round(float(row[36]), 4),
                    "label": str(org_epoch.labels[i]),
                    "score": round(float(cal_scores[i]), 4),
                    "alert": bool(alerts[i]),
                }
            )

        now_iso = _utc_now_iso()
        dp_vec_list = [float(x) for x in prof_rel.noisy_vector]
        self.state = _sanitize_json(
            {
                "org_id": self.org_id,
                "name": self.display_name,
                "display_name": self.display_name,
                "port": self.port,
                "coordinator_url": self.coordinator_url,
                "detector": self.detector_label,
                "detector_label": self.detector_label,
                "detector_short": self.detector_short,
                "detector_full": self.detector_full,
                "initialized": True,
                "epoch": idx,
                "epoch_idx": idx,
                "global_epoch_id": int(org_epoch.epoch_id),
                "scenario": req.scenario,
                "epsilon": _format_epsilon(eps_val),
                "sigma": float(dp_prof_mech.sigma),
                "raw_alerts": raw_alert_count,
                "total_flows": n_flows,
                "flow_count": n_flows,
                "noisy_count": float(prof_rel.noisy_count),
                "dp_bytes": int(prof_rel.bytes_sent),
                "group_names": list(GROUP_NAMES),
                "raw_profile": [float(x) for x in raw_norm_prof],
                "dp_profile": [float(x) for x in dp_norm_prof],
                "dp_vector_9d": dp_vec_list,
                "dp_packet_9d": dp_vec_list,
                "recent_flows": recent_flows,
                "flows": recent_flows,
                "last_updated": now_iso,
            }
        )

        dp_report = DPReportPayload(
            org_id=self.org_id,
            epoch_idx=idx,
            global_epoch_id=int(org_epoch.epoch_id),
            scenario=req.scenario,
            epsilon=_format_epsilon(eps_val),
            sigma=float(dp_prof_mech.sigma),
            dp_vector_9d=dp_vec_list,
            dp_bytes=int(prof_rel.bytes_sent),
            score_vector_2d=[float(x) for x in score_rel.noisy_vector],
            binary_vector_1d=[float(x) for x in bin_rel.noisy_vector],
        )
        return self.state, dp_report


def create_org_app(
    org_id: str,
    port: int | None = None,
    coordinator_url: str = f"http://localhost:{COORDINATOR_PORT}",
    detector_kind: str | None = None,
) -> FastAPI:
    """Create FastAPI app for a single IoT organisation node."""
    resolved_port = ORG_PORTS[org_id] if port is None else int(port)
    runtime = OrgNodeRuntime(
        org_id=org_id,
        port=resolved_port,
        coordinator_url=coordinator_url,
        detector_kind=detector_kind,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(runtime.initialize)
        yield

    app = FastAPI(title=f"SentinelFL {runtime.display_name}", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = _load_html_or_placeholder(
            "org_node.html",
            f"SentinelFL - {runtime.display_name} (:{resolved_port})",
            "/api/state",
        )
        return HTMLResponse(content=html)

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(content=_sanitize_json(runtime.state))

    @app.post("/api/reset")
    async def reset_state() -> JSONResponse:
        return JSONResponse(content=_sanitize_json(runtime.reset()))

    @app.post("/api/run_epoch")
    async def run_epoch(req: RunEpochRequest) -> JSONResponse:
        local_state, dp_report = await asyncio.to_thread(runtime.run_local_epoch, req)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{runtime.coordinator_url}/api/report",
                json=dp_report.model_dump(),
            )
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Coordinator /api/report failed ({resp.status_code}): {resp.text}",
                )
        return JSONResponse(
            content=_sanitize_json(
                {
                    "status": "ok",
                    "org_id": runtime.org_id,
                    "dp_bytes": dp_report.dp_bytes,
                    "noisy_count": local_state["noisy_count"],
                    "raw_alerts": local_state["raw_alerts"],
                    "raw_profile": local_state["raw_profile"],
                }
            )
        )

    return app
