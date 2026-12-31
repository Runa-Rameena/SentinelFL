"use client";

import React, { useCallback, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  BookOpen,
  Cpu,
  Globe,
  Pause,
  Play,
  Radio,
  RotateCcw,
  ShieldCheck,
  SkipForward,
  Wifi,
  WifiOff,
} from "lucide-react";
import ProfileRadar from "@/components/ProfileRadar";
import SimilarityMatrix from "@/components/SimilarityMatrix";
import BaselineRace from "@/components/BaselineRace";
import BenchmarkExplorer from "@/components/BenchmarkExplorer";
import OrgInspectorDrawer from "@/components/OrgInspectorDrawer";
import CaseStudiesSection from "@/components/CaseStudiesSection";
import {
  checkCoordinatorOnline,
  fetchCoordinatorState,
  fetchLocalResults,
  fetchOrgNodeState,
  resetCoordinator,
  stepCoordinatorEpoch,
} from "@/lib/api";
import {
  createInitialSimState,
  SCENARIO_META,
  simulateEpoch,
} from "@/lib/simulator";
import type {
  AblationRow,
  BenchmarkRow,
  CoordinatorState,
  EpochHistoryEntry,
  OrgId,
  ScenarioId,
} from "@/types/sentinelfl";

const Constellation3D = dynamic(
  () => import("@/components/Constellation3D"),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full w-full items-center justify-center rounded-2xl border border-sky-500/20 bg-[#040711] font-mono text-xs text-sky-400">
        Initializing 3D Privacy Constellation...
      </div>
    ),
  }
);

const EPSILONS: (number | string)[] = [0.5, 1, 2, 5, 10, "inf"];
const SCENARIOS: ScenarioId[] = [
  "A_benign_drift",
  "B_shared_attack",
  "C_concurrent_unrelated",
  "D_unseen_holdout",
];

type DashboardTab = "observatory" | "cases" | "telemetry" | "benchmarks";

export default function ObservatoryPage() {
  const [activeTab, setActiveTab] = useState<DashboardTab>("observatory");
  const [state, setState] = useState<CoordinatorState>(() =>
    createInitialSimState()
  );
  const [mode, setMode] = useState<"simulation" | "live">("simulation");
  const [liveAvailable, setLiveAvailable] = useState(false);

  const [scenario, setScenario] = useState<ScenarioId>("B_shared_attack");
  const [epsilon, setEpsilon] = useState<number | string>(2);
  const [kClique, setKClique] = useState<number>(3);
  const [tauSim, setTauSim] = useState<number>(0.72);
  const [selectedOrg, setSelectedOrg] = useState<OrgId | null>(null);
  const [autoPlay, setAutoPlay] = useState(false);
  const [stepping, setStepping] = useState(false);
  const [history, setHistory] = useState<EpochHistoryEntry[]>([]);

  const [benchmarks, setBenchmarks] = useState<BenchmarkRow[]>([]);
  const [ablations, setAblations] = useState<AblationRow[]>([]);

  useEffect(() => {
    let mounted = true;
    (async () => {
      const [online, localRes] = await Promise.all([
        checkCoordinatorOnline(),
        fetchLocalResults(),
      ]);
      if (!mounted) return;
      setBenchmarks(localRes.benchmarks);
      setAblations(localRes.ablations);
      setLiveAvailable(online);
      if (online) {
        try {
          const liveState = await fetchCoordinatorState();
          if (mounted) {
            setState(liveState);
            setMode("live");
          }
        } catch {
          // stay in simulation mode
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (mode !== "live" || !selectedOrg) return;
    const node = state.orgs[selectedOrg];
    if (!node) return;
    let active = true;
    fetchOrgNodeState(node.port).then((liveNode) => {
      if (!active || !liveNode) return;
      setState((prev) => ({
        ...prev,
        orgs: {
          ...prev.orgs,
          [selectedOrg]: { ...prev.orgs[selectedOrg], ...liveNode },
        },
      }));
    });
    return () => {
      active = false;
    };
  }, [mode, selectedOrg, state.epoch]);

  const runEpochForScenario = useCallback(
    async (targetScenario: ScenarioId) => {
      if (stepping) return;
      setStepping(true);
      setScenario(targetScenario);
      try {
        let nextState: CoordinatorState;
        const nextEpoch = state.epoch + 1;
        if (mode === "live") {
          nextState = await stepCoordinatorEpoch({
            scenario: targetScenario,
            epochIdx: nextEpoch,
            epsilon,
            k: kClique,
            tauSim,
          });
        } else {
          nextState = simulateEpoch({
            scenario: targetScenario,
            epochIdx: nextEpoch,
            epsilon,
            k: kClique,
            tauSim,
          });
        }
        setState(nextState);
        setHistory((prev) => [
          ...prev.slice(-11),
          {
            epoch: nextState.epoch,
            scenario: nextState.scenario,
            epsilon: nextState.epsilon,
            k: nextState.k,
            corroborated: nextState.decision.corroborated,
            ground_truth: nextState.ground_truth_coordinated,
            max_clique: nextState.decision.max_clique_size,
            dp_bytes: nextState.decision.total_dp_bytes,
            reporting_count: nextState.nodes.filter((n) => n.reporting).length,
            corroborated_orgs: nextState.decision.corroborated_orgs,
          },
        ]);
      } catch {
        setLiveAvailable(false);
        setMode("simulation");
        const fallback = simulateEpoch({
          scenario: targetScenario,
          epochIdx: state.epoch + 1,
          epsilon,
          k: kClique,
          tauSim,
        });
        setState(fallback);
      } finally {
        setStepping(false);
      }
    },
    [stepping, state.epoch, mode, epsilon, kClique, tauSim]
  );

  const handleStep = useCallback(() => {
    runEpochForScenario(scenario);
  }, [runEpochForScenario, scenario]);

  const handleRunCaseAndView3D = useCallback(
    (sc: ScenarioId) => {
      runEpochForScenario(sc);
      setActiveTab("observatory");
    },
    [runEpochForScenario]
  );

  const handleReset = useCallback(async () => {
    setAutoPlay(false);
    setHistory([]);
    if (mode === "live") {
      try {
        const resetState = await resetCoordinator();
        setState(resetState);
        return;
      } catch {
        setMode("simulation");
      }
    }
    setState(createInitialSimState());
  }, [mode]);

  useEffect(() => {
    if (!autoPlay) return;
    const timer = setInterval(() => {
      handleStep();
    }, 2400);
    return () => clearInterval(timer);
  }, [autoPlay, handleStep]);

  const handleSelectOrg = (orgId: OrgId) => {
    setSelectedOrg((prev) => (prev === orgId ? null : orgId));
  };

  const selectedNode = selectedOrg ? state.orgs[selectedOrg] : null;

  const navTabs: { id: DashboardTab; label: string; icon: React.ReactNode }[] = [
    { id: "observatory", label: "3D Observatory", icon: <Globe className="h-3.5 w-3.5" /> },
    { id: "cases", label: "Cases A–D", icon: <BookOpen className="h-3.5 w-3.5" /> },
    { id: "telemetry", label: "Telemetry & Matrix", icon: <Activity className="h-3.5 w-3.5" /> },
    { id: "benchmarks", label: "Node & Benchmarks", icon: <Cpu className="h-3.5 w-3.5" /> },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-[#040711] text-slate-100 lg:h-screen lg:overflow-hidden">
      {/* Top Command Header */}
      <header className="shrink-0 border-b border-sky-500/15 bg-[#040711]/95 px-6 py-3 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1560px] flex-wrap items-center justify-between gap-4">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-sky-400/40 bg-sky-500/15 shadow-[0_0_20px_rgba(56,189,248,0.25)]">
              <ShieldCheck className="h-5 w-5 text-sky-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-mono text-sm font-bold tracking-wider text-slate-100">
                  SENTINEL<span className="text-sky-400">FL</span>
                </h1>
                <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  3D OBSERVATORY
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Privacy-Preserving IoT Anomaly Corroboration
              </p>
            </div>
          </div>

          {/* Clickable Dashboard Tabs */}
          <nav className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-800/90 bg-slate-900/70 p-1 font-mono text-[11px]">
            {navTabs.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                    active
                      ? "bg-sky-500/20 font-semibold text-sky-200 ring-1 ring-sky-400/50 shadow-[0_0_12px_rgba(56,189,248,0.2)]"
                      : "text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
                  }`}
                >
                  {tab.icon}
                  {tab.label}
                </button>
              );
            })}
          </nav>

          {/* Primary Controls */}
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                if (liveAvailable) {
                  setMode((m) => (m === "live" ? "simulation" : "live"));
                }
              }}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-[11px] transition ${
                mode === "live"
                  ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-200"
              }`}
            >
              {mode === "live" ? (
                <Wifi className="h-3.5 w-3.5" />
              ) : (
                <WifiOff className="h-3.5 w-3.5" />
              )}
              {mode === "live" ? "LIVE :8000" : "SIMULATION"}
            </button>

            <button
              type="button"
              onClick={handleStep}
              disabled={stepping}
              className="flex items-center gap-1.5 rounded-lg border border-sky-400/60 bg-sky-500/20 px-3.5 py-1.5 font-mono text-xs font-semibold text-sky-200 transition hover:bg-sky-500/30 disabled:opacity-50"
            >
              <SkipForward className="h-3.5 w-3.5" />
              Step Epoch
            </button>

            <button
              type="button"
              onClick={() => setAutoPlay((v) => !v)}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold transition ${
                autoPlay
                  ? "border-rose-400/70 bg-rose-500/20 text-rose-200"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
              }`}
            >
              {autoPlay ? (
                <Pause className="h-3.5 w-3.5" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {autoPlay ? "Pause" : "Auto"}
            </button>

            <button
              type="button"
              onClick={handleReset}
              title="Reset network"
              className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 font-mono text-xs text-slate-400 hover:border-slate-700 hover:text-slate-200"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Active Dashboard Viewport (No page scrolling needed) */}
      <main className="mx-auto flex w-full max-w-[1560px] flex-1 flex-col overflow-y-auto px-6 py-5 lg:overflow-hidden">
        {/* TAB 1: 3D OBSERVATORY (kept mounted to preserve WebGL + drei Html portals) */}
        <div
          className={
            activeTab === "observatory"
              ? "grid h-full min-h-0 grid-cols-1 gap-6 lg:grid-cols-12"
              : "hidden"
          }
        >
            <div className="h-[480px] lg:col-span-8 lg:h-full">
              <Constellation3D
                state={state}
                selectedOrg={selectedOrg}
                onSelectOrg={handleSelectOrg}
              />
            </div>

            <div className="flex min-h-0 flex-col justify-between gap-4 overflow-y-auto pr-1 lg:col-span-4">
              {/* Active Verdict Card */}
              <div className="glass-panel flex flex-col gap-3 rounded-2xl p-4">
                <div className="flex items-center justify-between font-mono text-[11px] text-slate-400">
                  <span className="flex items-center gap-2 uppercase tracking-wider">
                    <Radio
                      className={`h-3.5 w-3.5 ${
                        state.decision.corroborated
                          ? "animate-pulse text-rose-400"
                          : "text-sky-400"
                      }`}
                    />
                    Epoch #{state.epoch}
                  </span>
                  <span className="text-emerald-300">
                    {state.decision.total_dp_bytes} B/ep
                  </span>
                </div>

                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    {SCENARIO_META[state.scenario]?.label ?? state.scenario}
                  </h2>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    {state.description}
                  </p>
                </div>

                <div
                  className={`rounded-xl border px-3 py-2 font-mono text-xs font-semibold ${
                    state.decision.corroborated
                      ? "border-rose-500/50 bg-rose-500/15 text-rose-200"
                      : "border-sky-500/35 bg-sky-500/10 text-sky-200"
                  }`}
                >
                  {state.decision.summary}
                </div>
              </div>

              {/* Scenario & Privacy Controls */}
              <div className="glass-panel flex flex-col gap-3.5 rounded-2xl p-4 font-mono text-xs">
                <div>
                  <div className="mb-2 text-[10px] uppercase tracking-wider text-slate-400">
                    Active Scenario
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {SCENARIOS.map((sc) => {
                      const active = scenario === sc;
                      const meta = SCENARIO_META[sc];
                      return (
                        <button
                          key={sc}
                          type="button"
                          onClick={() => setScenario(sc)}
                          className={`rounded-lg border px-2.5 py-1.5 text-left text-[11px] transition ${
                            active
                              ? meta.groundTruth
                                ? "border-rose-400/70 bg-rose-500/20 text-rose-200"
                                : "border-sky-400/70 bg-sky-500/20 text-sky-200"
                              : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                          }`}
                        >
                          {meta.short}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div>
                  <div className="mb-1.5 flex justify-between text-[10px] uppercase tracking-wider text-slate-400">
                    <span>Privacy Budget (ε)</span>
                    <span className="text-cyan-300">σ = {state.sigma.toFixed(2)}</span>
                  </div>
                  <div className="grid grid-cols-6 gap-1">
                    {EPSILONS.map((eps) => (
                      <button
                        key={String(eps)}
                        type="button"
                        onClick={() => setEpsilon(eps)}
                        className={`rounded-md py-1 text-[11px] transition ${
                          String(epsilon) === String(eps)
                            ? "bg-cyan-500/25 font-bold text-cyan-200 ring-1 ring-cyan-400/60"
                            : "bg-slate-900 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {eps === "inf" ? "∞" : eps}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <div className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-400">
                      Clique Size (k)
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {[2, 3].map((kVal) => (
                        <button
                          key={kVal}
                          type="button"
                          onClick={() => setKClique(kVal)}
                          className={`rounded-md py-1 text-[11px] transition ${
                            kClique === kVal
                              ? "bg-sky-500/25 font-bold text-sky-200 ring-1 ring-sky-400/60"
                              : "bg-slate-900 text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          k = {kVal}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="mb-1.5 flex justify-between text-[10px] uppercase tracking-wider text-slate-400">
                      <span>τ_sim</span>
                      <span className="text-sky-300">{tauSim.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={0.9}
                      step={0.02}
                      value={tauSim}
                      onChange={(e) => setTauSim(Number(e.target.value))}
                      className="mt-1.5 h-1.5 w-full accent-sky-400"
                    />
                  </div>
                </div>

                {/* Quick Org Selector */}
                <div className="border-t border-slate-800/80 pt-3">
                  <div className="mb-2 text-[10px] uppercase tracking-wider text-slate-400">
                    Org Nodes (Select to Inspect)
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {state.nodes.map((n) => (
                      <button
                        key={n.org_id}
                        type="button"
                        onClick={() => handleSelectOrg(n.org_id)}
                        className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[10px] transition ${
                          selectedOrg === n.org_id
                            ? "border-sky-400 bg-sky-500/20 text-sky-200"
                            : n.in_clique
                              ? "border-rose-500/50 bg-rose-500/10 text-rose-200"
                              : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        <span className="font-bold">{n.org_id}</span>
                        <span className="text-slate-400">{n.detector_short}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {history.length > 0 && (
                <div className="glass-panel rounded-2xl p-3">
                  <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    Recent Epoch History
                  </div>
                  <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                    {history.map((h) => (
                      <div
                        key={h.epoch}
                        className={`flex shrink-0 flex-col items-center rounded-lg border px-2.5 py-1 font-mono text-[10px] ${
                          h.corroborated
                            ? "border-rose-500/60 bg-rose-500/15 text-rose-200"
                            : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                        }`}
                      >
                        <span className="font-bold">E{h.epoch}</span>
                        <span className="text-[9px] text-slate-400">
                          c={h.max_clique}/{h.k}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

        {/* TAB 2: CASES A-D DASHBOARD */}
        {activeTab === "cases" && (
          <div className="flex h-full flex-col justify-center">
            <CaseStudiesSection
              activeScenario={scenario}
              onRunScenario={handleRunCaseAndView3D}
            />
          </div>
        )}

        {/* TAB 3: TELEMETRY & MATRIX DASHBOARD */}
        {activeTab === "telemetry" && (
          <div className="flex h-full flex-col gap-5">
            <div className="glass-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-3">
              <div>
                <h2 className="font-mono text-xs font-bold uppercase tracking-wider text-slate-100">
                  Cross-Organisation Behavioural Telemetry — Epoch #{state.epoch}
                </h2>
                <p className="text-[11px] text-slate-400">
                  {SCENARIO_META[state.scenario]?.label} · ε={state.epsilon} · k={state.k}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                <button
                  type="button"
                  onClick={() => setSelectedOrg(null)}
                  className={`rounded-lg border px-2.5 py-1 transition ${
                    selectedOrg === null
                      ? "border-sky-400 bg-sky-500/20 text-sky-200"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  All 5 Orgs
                </button>
                {state.nodes.map((n) => (
                  <button
                    key={n.org_id}
                    type="button"
                    onClick={() => handleSelectOrg(n.org_id)}
                    className={`rounded-lg border px-2.5 py-1 transition ${
                      selectedOrg === n.org_id
                        ? "border-sky-400 bg-sky-500/20 text-sky-200"
                        : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {n.org_id} ({n.detector_short})
                  </button>
                ))}
              </div>
            </div>

            <div className="grid flex-1 min-h-0 grid-cols-1 gap-6 lg:grid-cols-3">
              <ProfileRadar state={state} selectedOrg={selectedOrg} />
              <SimilarityMatrix
                state={state}
                selectedOrg={selectedOrg}
                onSelectOrg={handleSelectOrg}
              />
              <BaselineRace state={state} />
            </div>
          </div>
        )}

        {/* TAB 4: NODE INSPECTOR & BENCHMARKS DASHBOARD */}
        {activeTab === "benchmarks" && (
          <div className="flex h-full flex-col gap-5">
            <div className="glass-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-3">
              <div>
                <h2 className="font-mono text-xs font-bold uppercase tracking-wider text-slate-100">
                  Org Node Inspector &amp; Verified CICIoT2023 Benchmarks
                </h2>
                <p className="text-[11px] text-slate-400">
                  Select an organisation to inspect its isolated local flows and 72-byte DP egress packet.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                {state.nodes.map((n) => (
                  <button
                    key={n.org_id}
                    type="button"
                    onClick={() => setSelectedOrg(n.org_id)}
                    className={`rounded-lg border px-2.5 py-1 transition ${
                      selectedOrg === n.org_id
                        ? "border-sky-400 bg-sky-500/20 text-sky-200"
                        : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {n.org_id} · {n.detector_short}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid flex-1 min-h-0 grid-cols-1 gap-6 lg:grid-cols-2">
              <OrgInspectorDrawer
                node={selectedNode}
                groupNames={state.group_names}
                mMin={state.m_min}
                onClearSelection={() => setSelectedOrg(null)}
              />
              <BenchmarkExplorer
                benchmarks={benchmarks}
                ablations={ablations}
                activeEpsilon={epsilon}
                activeK={kClique}
              />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
