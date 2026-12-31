"""Layer 7 (Coordinator Service): Central Coordinator HTTP FastAPI service (:8000).

What it does:
    Orchestrates synchronized multi-org evaluation epochs across ports
    `:8001..8005`, receives ONLY 9D DP releases (plus baseline comparison
    vectors) at `/api/report`, executes Layer 5 `CentralCoordinator` k-clique
    corroboration across all baselines, and serves live telemetry to the UI.

Why it exists:
    Decouples cross-organisation corroboration from local raw flow processing so
    the Central Coordinator operates strictly on differentially-private 72-byte
    summaries.
"""

from __future__ import annotations

import asyncio
import csv
import math
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from sentinelfl.layer1_data.epoch_stream import SCENARIO_NAMES, build_epoch_stream
from sentinelfl.layer1_data.non_iid_partitioner import (
    ORG_IDS,
    PartitionedDataset,
    load_sample_dataset,
    partition_benign_non_iid,
)
from sentinelfl.layer1_data.schema import GROUP_NAMES
from sentinelfl.layer2_detectors import BaseOrgDetector, create_detector
from sentinelfl.layer3_profiling.ecdf_tail_profiler import UnifiedECDFProfiler
from sentinelfl.layer4_privacy.gaussian_dp import (
    DEFAULT_DELTA,
    PROFILE_DIM,
    SENSITIVITY_L2,
    DPMechanism,
    DPRelease,
    compute_score_epoch_sum,
)
from sentinelfl.layer5_corroboration.baselines import (
    CentralCoordinator,
    CoordinationDecision,
)
from sentinelfl.layer5_corroboration.clique_detector import max_clique_size
from sentinelfl.layer5_corroboration.similarity import (
    DEFAULT_M_MIN,
    DEFAULT_SIM_THRESHOLD,
)
from sentinelfl.layer7_network.org_node_service import (
    BENCHMARK_CSV_PATH,
    DETECTOR_SHORT,
    ORG_DISPLAY_NAMES,
    ORG_PORTS,
    DPReportPayload,
    _format_epsilon,
    _load_html_or_placeholder,
    _parse_epsilon,
    _sanitize_json,
    _utc_now_iso,
    get_org_detector_map,
)


class CoordinatorStepRequest(BaseModel):
    scenario: str = "B_shared_attack"
    epoch_idx: int | None = None
    epsilon: float | str = 2.0
    k_clique: int | None = None
    k: int = 3
    tau_sim: float = DEFAULT_SIM_THRESHOLD
    m_min: float = DEFAULT_M_MIN
    seed: int = 42


def _build_val_score_epochs(
    dataset: PartitionedDataset,
    detector_map: dict[str, str],
    seed: int,
    epoch_size: int = 200,
    max_epochs: int = 8,
) -> list[dict[str, np.ndarray]]:
    """Build disjoint benign validation score epochs for calibrating `calibrated_score`."""
    detectors: dict[str, BaseOrgDetector] = {}
    for idx, org_id in enumerate(ORG_IDS):
        train_df = dataset.get_org_split(org_id, "train")
        val_df = dataset.get_org_split(org_id, "val")
        det = create_detector(
            kind=detector_map[org_id],
            target_fpr=0.015,
            random_state=seed + idx,
            org_id=org_id,
        )
        det.fit(train_df, val_df)
        detectors[org_id] = det
        # Fit profiler only to mirror org initialization if needed; not required for score_epochs
        _ = UnifiedECDFProfiler(preprocessor=det.preprocessor)

    min_val_len = min(len(dataset.org_splits[org_id]["val"]) for org_id in ORG_IDS)
    n_epochs = min(max_epochs, min_val_len // epoch_size)
    val_score_epochs: list[dict[str, np.ndarray]] = []
    for ep_idx in range(n_epochs):
        start = ep_idx * epoch_size
        stop = start + epoch_size
        score_map: dict[str, np.ndarray] = {}
        for org_id in ORG_IDS:
            val_slice = dataset.get_org_split(org_id, "val").iloc[start:stop]
            det = detectors[org_id]
            scores = det.score(val_slice)
            alerts = det.alerts_from_scores(scores)
            cal_scores = det.calibrate_scores(scores)
            score_map[org_id] = compute_score_epoch_sum(alerts=alerts, calibrated_scores=cal_scores)
        val_score_epochs.append(score_map)
    return val_score_epochs


class CoordinatorRuntime:
    """In-memory state for the Central Coordinator (:8000)."""

    def __init__(
        self,
        org_urls: dict[str, str] | None = None,
        seed: int = 42,
        epoch_size: int = 200,
        epochs_per_scenario: int = 4,
        detector_map: dict[str, str] | None = None,
    ) -> None:
        self.org_urls = org_urls or {
            org_id: f"http://localhost:{port}" for org_id, port in ORG_PORTS.items()
        }
        self.seed = int(seed)
        self.epoch_size = int(epoch_size)
        self.epochs_per_scenario = int(epochs_per_scenario)
        self.detector_map = get_org_detector_map(detector_map)

        self.val_score_epochs: list[dict[str, np.ndarray]] = []
        self.scenario_meta: dict[str, list[dict[str, Any]]] = {}
        self.ready = False

        self.next_epoch_idx: int = 0
        self.pending_reports: dict[str, DPReportPayload] = {}
        self.state: dict[str, Any] = self._empty_state()

    def _empty_state(self) -> dict[str, Any]:
        orgs_dict: dict[str, Any] = {}
        nodes_list: list[dict[str, Any]] = []
        for org_id in ORG_IDS:
            port = ORG_PORTS[org_id]
            det_full = self.detector_map[org_id]
            entry = {
                "org_id": org_id,
                "name": ORG_DISPLAY_NAMES[org_id],
                "display_name": ORG_DISPLAY_NAMES[org_id],
                "port": port,
                "url": self.org_urls[org_id],
                "detector": DETECTOR_SHORT[det_full],
                "detector_short": DETECTOR_SHORT[det_full],
                "detector_full": det_full,
                "status": "idle",
                "raw_alerts": 0,
                "noisy_count": 0.0,
                "dp_bytes": 72,
                "bytes_sent": 72,
                "raw_profile": [0.0] * PROFILE_DIM,
                "dp_profile": [0.0] * PROFILE_DIM,
                "dp_vector_9d": [0.0] * (PROFILE_DIM + 1),
                "in_clique": False,
                "corroborated": False,
                "reporting": False,
                "online": True,
            }
            orgs_dict[org_id] = entry
            nodes_list.append(entry)

        return {
            "initialized": False,
            "epoch": 0,
            "epoch_idx": 0,
            "global_epoch_id": 0,
            "scenario": "B_shared_attack",
            "description": "Click Step to run a synchronized 5-organisation epoch.",
            "ground_truth_coordinated": False,
            "epsilon": 2.0,
            "sigma": 0.0,
            "k": 3,
            "k_clique": 3,
            "tau_sim": DEFAULT_SIM_THRESHOLD,
            "m_min": DEFAULT_M_MIN,
            "group_names": list(GROUP_NAMES),
            "decision": {
                "corroborated": False,
                "ground_truth_coordinated": False,
                "corroborated_orgs": [],
                "corroborating_edges": [],
                "max_clique_size": 0,
                "total_dp_bytes": 0,
                "summary": "Awaiting first synchronized epoch.",
            },
            "baselines": {
                "local_only": {"corroborated": False, "alerting_orgs": [], "bytes": 0, "detail": "No cross-org sharing"},
                "binary": {"corroborated": False, "alerting_orgs": [], "bytes": 0, "detail": "Awaiting epoch"},
                "calibrated_score": {"corroborated": False, "alerting_orgs": [], "bytes": 0, "detail": "Awaiting epoch"},
                "dp_profile": {"corroborated": False, "alerting_orgs": [], "bytes": 0, "detail": "Awaiting epoch"},
            },
            "decisions": {},
            "orgs": orgs_dict,
            "nodes": nodes_list,
            "pairwise_similarity": [[None] * len(ORG_IDS) for _ in ORG_IDS],
            "dp_profile_matrix": [[0.0] * PROFILE_DIM for _ in ORG_IDS],
            "last_updated": None,
        }

    def initialize(self) -> None:
        if self.ready:
            return
        df = load_sample_dataset()
        dataset: PartitionedDataset = partition_benign_non_iid(df=df, seed=self.seed, use_cache=True)
        self.val_score_epochs = _build_val_score_epochs(
            dataset=dataset,
            detector_map=self.detector_map,
            seed=self.seed,
            epoch_size=self.epoch_size,
        )
        stream = build_epoch_stream(
            dataset=dataset,
            seed=self.seed,
            epoch_size=self.epoch_size,
            epochs_per_scenario=self.epochs_per_scenario,
        )
        meta: dict[str, list[dict[str, Any]]] = {s: [] for s in SCENARIO_NAMES}
        for ep in stream:
            meta[ep.scenario].append(
                {
                    "epoch_id": int(ep.epoch_id),
                    "ground_truth_coordinated": bool(ep.ground_truth_coordinated),
                    "description": ep.description,
                }
            )
        self.scenario_meta = meta
        self.ready = True

    def reset(self) -> dict[str, Any]:
        self.next_epoch_idx = 0
        self.pending_reports.clear()
        self.state = self._empty_state()
        return self.state

    def evaluate_reports(
        self,
        req: CoordinatorStepRequest,
        epoch_idx: int,
        node_responses: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        self.initialize()
        if req.scenario not in self.scenario_meta:
            raise HTTPException(status_code=400, detail=f"Unknown scenario: {req.scenario}")

        k_val = int(req.k_clique if req.k_clique is not None else req.k)
        eps_val = _parse_epsilon(req.epsilon)
        tau_sim = float(req.tau_sim)
        m_min = float(req.m_min)

        meta_list = self.scenario_meta[req.scenario]
        ep_meta = meta_list[epoch_idx % len(meta_list)]

        dp_profile_payloads: dict[str, DPRelease] = {}
        dp_score_payloads: dict[str, DPRelease] = {}
        dp_binary_payloads: dict[str, DPRelease] = {}
        local_only_payloads: dict[str, np.ndarray] = {}

        sigma_val = 0.0
        for org_id in ORG_IDS:
            rep = self.pending_reports.get(org_id)
            if rep is None:
                raise HTTPException(
                    status_code=502,
                    detail=f"Missing DP report from {org_id} after /api/run_epoch",
                )
            sigma_val = float(rep.sigma)
            vec_9d = np.asarray(rep.dp_vector_9d, dtype=np.float64)
            dp_profile_payloads[org_id] = DPRelease(
                noisy_vector=vec_9d,
                raw_count=0,
                epsilon=eps_val,
                delta=DEFAULT_DELTA,
                sigma=sigma_val,
                bytes_sent=int(rep.dp_bytes),
            )
            vec_2d = np.asarray(rep.score_vector_2d, dtype=np.float64)
            dp_score_payloads[org_id] = DPRelease(
                noisy_vector=vec_2d,
                raw_count=0,
                epsilon=eps_val,
                delta=DEFAULT_DELTA,
                sigma=sigma_val,
                bytes_sent=int(vec_2d.size * 8),
            )
            vec_1d = np.asarray(rep.binary_vector_1d, dtype=np.float64)
            dp_binary_payloads[org_id] = DPRelease(
                noisy_vector=vec_1d,
                raw_count=0,
                epsilon=eps_val,
                delta=DEFAULT_DELTA,
                sigma=sigma_val,
                bytes_sent=int(vec_1d.size * 8),
            )
            local_only_payloads[org_id] = np.empty(0, dtype=np.float64)

        dec_local = CentralCoordinator(baseline="local_only", k=k_val, m_min=m_min).evaluate_epoch(
            local_only_payloads
        )
        dec_binary = CentralCoordinator(baseline="binary", k=k_val, m_min=m_min).evaluate_epoch(
            dp_binary_payloads
        )

        dp_score_mech = DPMechanism(
            epsilon=eps_val, delta=DEFAULT_DELTA, sensitivity=SENSITIVITY_L2, seed=req.seed
        )
        coord_score = CentralCoordinator(baseline="calibrated_score", k=k_val, m_min=m_min)
        coord_score.calibrate_from_raw_benign(
            self.val_score_epochs, dp_mechanism=dp_score_mech, n_repeats=20, seed=req.seed + 1000
        )
        dec_score = coord_score.evaluate_epoch(dp_score_payloads)

        coord_dp = CentralCoordinator(
            baseline="dp_profile", k=k_val, m_min=m_min, threshold=tau_sim
        )
        dec_dp = coord_dp.evaluate_epoch(dp_profile_payloads)

        sim_matrix = dec_dp.similarity_matrix
        assert sim_matrix is not None

        corroborating_edges: list[list[Any]] = []
        reporting_set = set(dec_dp.reporting_orgs)
        for i in range(len(ORG_IDS)):
            for j in range(i + 1, len(ORG_IDS)):
                org_a, org_b = ORG_IDS[i], ORG_IDS[j]
                if org_a in reporting_set and org_b in reporting_set:
                    sim_val = float(sim_matrix[i, j])
                    if not math.isnan(sim_val) and sim_val >= tau_sim:
                        corroborating_edges.append([org_a, org_b, round(sim_val, 4)])

        max_clique = max_clique_size(
            dec_dp.reporting_orgs, sim_matrix, dec_dp.org_order, tau_sim
        )

        orgs_dict: dict[str, Any] = {}
        nodes_list: list[dict[str, Any]] = []
        dp_profile_matrix: list[list[float]] = []

        for org_id in ORG_IDS:
            rep = self.pending_reports[org_id]
            node_resp = node_responses.get(org_id, {})
            vec_9d = np.asarray(rep.dp_vector_9d, dtype=np.float64)
            noisy_count = float(vec_9d[PROFILE_DIM])
            dp_norm = (vec_9d[:PROFILE_DIM] / max(noisy_count, m_min)).tolist()
            dp_profile_matrix.append(dp_norm)

            in_clique = org_id in dec_dp.corroborated_orgs
            is_reporting = org_id in reporting_set
            det_full = self.detector_map[org_id]
            entry = {
                "org_id": org_id,
                "name": ORG_DISPLAY_NAMES[org_id],
                "display_name": ORG_DISPLAY_NAMES[org_id],
                "port": ORG_PORTS[org_id],
                "url": self.org_urls[org_id],
                "detector": DETECTOR_SHORT[det_full],
                "detector_short": DETECTOR_SHORT[det_full],
                "detector_full": det_full,
                "status": "corroborated" if in_clique else ("reporting" if is_reporting else "benign"),
                "raw_alerts": int(node_resp.get("raw_alerts", 0)),
                "noisy_count": round(noisy_count, 2),
                "dp_bytes": int(rep.dp_bytes),
                "bytes_sent": int(rep.dp_bytes),
                "raw_profile": node_resp.get("raw_profile", [0.0] * PROFILE_DIM),
                "dp_profile": dp_norm,
                "dp_vector_9d": rep.dp_vector_9d,
                "in_clique": in_clique,
                "corroborated": in_clique,
                "reporting": is_reporting,
                "online": True,
            }
            orgs_dict[org_id] = entry
            nodes_list.append(entry)

        def _dec_to_dict(dec: CoordinationDecision) -> dict[str, Any]:
            return {
                "corroborated": bool(dec.corroborated),
                "corroborated_orgs": list(dec.corroborated_orgs),
                "reporting_orgs": list(dec.reporting_orgs),
                "threshold": None if dec.threshold is None else round(float(dec.threshold), 4),
                "bytes_received": int(dec.bytes_received),
                "similarity_matrix": None if dec.similarity_matrix is None else dec.similarity_matrix.tolist(),
            }

        gt = bool(ep_meta["ground_truth_coordinated"])
        if dec_dp.corroborated:
            summary = (
                f"CORROBORATED ({len(dec_dp.corroborated_orgs)}-org clique >= k={k_val}): "
                + ", ".join(dec_dp.corroborated_orgs)
            )
        else:
            summary = (
                f"NOT CORROBORATED (max clique {max_clique} < k={k_val}; "
                f"{len(dec_dp.reporting_orgs)} org(s) passed m_min={m_min:.0f} gate)"
            )

        now_iso = _utc_now_iso()
        self.state = _sanitize_json(
            {
                "initialized": True,
                "epoch": int(epoch_idx),
                "epoch_idx": int(epoch_idx),
                "global_epoch_id": int(ep_meta["epoch_id"]),
                "scenario": req.scenario,
                "description": ep_meta["description"],
                "ground_truth_coordinated": gt,
                "epsilon": _format_epsilon(eps_val),
                "sigma": round(sigma_val, 4),
                "k": k_val,
                "k_clique": k_val,
                "tau_sim": tau_sim,
                "m_min": m_min,
                "group_names": list(GROUP_NAMES),
                "decision": {
                    "corroborated": bool(dec_dp.corroborated),
                    "ground_truth_coordinated": gt,
                    "corroborated_orgs": list(dec_dp.corroborated_orgs),
                    "corroborating_edges": corroborating_edges,
                    "max_clique_size": int(max_clique),
                    "total_dp_bytes": int(dec_dp.bytes_received),
                    "summary": summary,
                },
                "baselines": {
                    "local_only": {
                        "corroborated": bool(dec_local.corroborated),
                        "alerting_orgs": [],
                        "bytes": 0,
                        "detail": "No cross-org coordination (local alerts only)",
                    },
                    "binary": {
                        "corroborated": bool(dec_binary.corroborated),
                        "alerting_orgs": list(dec_binary.reporting_orgs),
                        "bytes": int(dec_binary.bytes_received),
                        "detail": f"{len(dec_binary.reporting_orgs)}/{len(ORG_IDS)} orgs >= m_min (ignores attack type)",
                    },
                    "calibrated_score": {
                        "corroborated": bool(dec_score.corroborated),
                        "alerting_orgs": list(dec_score.corroborated_orgs),
                        "bytes": int(dec_score.bytes_received),
                        "detail": f"tau_score={dec_score.threshold:.3f}" if dec_score.threshold is not None else "",
                    },
                    "dp_profile": {
                        "corroborated": bool(dec_dp.corroborated),
                        "alerting_orgs": list(dec_dp.corroborated_orgs),
                        "bytes": int(dec_dp.bytes_received),
                        "detail": f"k={k_val}, tau_sim={tau_sim:.2f}, max_clique={max_clique}",
                    },
                },
                "decisions": {
                    "local_only": _dec_to_dict(dec_local),
                    "binary": _dec_to_dict(dec_binary),
                    "calibrated_score": _dec_to_dict(dec_score),
                    "dp_profile": _dec_to_dict(dec_dp),
                },
                "orgs": orgs_dict,
                "nodes": nodes_list,
                "pairwise_similarity": sim_matrix.tolist(),
                "dp_profile_matrix": dp_profile_matrix,
                "last_updated": now_iso,
            }
        )
        return self.state


def create_coordinator_app(
    org_urls: dict[str, str] | None = None,
    detector_map: dict[str, str] | None = None,
) -> FastAPI:
    """Create FastAPI app for the Central Coordinator (:8000)."""
    runtime = CoordinatorRuntime(org_urls=org_urls, detector_map=detector_map)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(runtime.initialize)
        yield

    app = FastAPI(title="SentinelFL Central Coordinator", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = _load_html_or_placeholder(
            "coordinator.html",
            "SentinelFL Central Coordinator (:8000)",
            "/api/state",
        )
        return HTMLResponse(content=html)

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(content=_sanitize_json(runtime.state))

    @app.post("/api/report")
    async def receive_report(payload: DPReportPayload) -> JSONResponse:
        if payload.org_id not in ORG_IDS:
            raise HTTPException(status_code=400, detail=f"Unknown org_id: {payload.org_id}")
        runtime.pending_reports[payload.org_id] = payload
        return JSONResponse(content={"status": "received", "org_id": payload.org_id})

    @app.post("/api/step")
    async def step_epoch(req: CoordinatorStepRequest) -> JSONResponse:
        epoch_idx = runtime.next_epoch_idx if req.epoch_idx is None else int(req.epoch_idx)
        k_val = int(req.k_clique if req.k_clique is not None else req.k)
        runtime.pending_reports.clear()

        run_body = {
            "scenario": req.scenario,
            "epoch_idx": epoch_idx,
            "epsilon": req.epsilon,
            "k": k_val,
            "m_min": req.m_min,
            "seed": req.seed,
        }

        node_responses: dict[str, dict[str, Any]] = {}
        async with httpx.AsyncClient(timeout=15.0) as client:
            tasks = {
                org_id: client.post(f"{url}/api/run_epoch", json=run_body)
                for org_id, url in runtime.org_urls.items()
            }
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for org_id, res in zip(tasks.keys(), results):
                if isinstance(res, Exception):
                    raise HTTPException(
                        status_code=502,
                        detail=f"Failed to contact {org_id} at {runtime.org_urls[org_id]}: {res}",
                    )
                if res.status_code >= 400:
                    raise HTTPException(
                        status_code=502,
                        detail=f"{org_id} returned {res.status_code}: {res.text}",
                    )
                node_responses[org_id] = res.json()

        updated_state = await asyncio.to_thread(
            runtime.evaluate_reports, req, epoch_idx, node_responses
        )
        runtime.next_epoch_idx = epoch_idx + 1
        return JSONResponse(content=_sanitize_json(updated_state))

    @app.post("/api/reset")
    async def reset_network() -> JSONResponse:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await asyncio.gather(
                *(client.post(f"{url}/api/reset") for url in runtime.org_urls.values()),
                return_exceptions=True,
            )
        return JSONResponse(content=_sanitize_json(runtime.reset()))

    @app.get("/api/benchmarks")
    async def get_benchmarks() -> JSONResponse:
        if not BENCHMARK_CSV_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Benchmark CSV not found: {BENCHMARK_CSV_PATH}",
            )
        rows: list[dict[str, Any]] = []
        with BENCHMARK_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                parsed: dict[str, Any] = {}
                for col, val in raw_row.items():
                    if col == "baseline":
                        parsed[col] = val
                    elif col == "k":
                        parsed[col] = int(float(val))
                    elif col == "epsilon":
                        parsed[col] = "inf" if val.strip().lower() == "inf" else float(val)
                    else:
                        parsed[col] = float(val)
                rows.append(parsed)
        return JSONResponse(content=_sanitize_json({"rows": rows}))

    @app.get("/api/ablations")
    async def get_ablations() -> JSONResponse:
        ablation_path = BENCHMARK_CSV_PATH.parent / "ablation_comparison.csv"
        if not ablation_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Ablation CSV not found: {ablation_path}",
            )
        rows: list[dict[str, Any]] = []
        with ablation_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                parsed: dict[str, Any] = {}
                for col, val in raw_row.items():
                    s = (val or "").strip()
                    if s.lower() == "inf":
                        parsed[col] = "inf"
                    else:
                        try:
                            parsed[col] = float(s) if "." in s or "e" in s.lower() else int(s)
                        except ValueError:
                            parsed[col] = s
                rows.append(parsed)
        return JSONResponse(content=_sanitize_json({"rows": rows}))

    return app
