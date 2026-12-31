"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, Play, ShieldAlert, ShieldCheck } from "lucide-react";
import type { ScenarioId } from "@/types/sentinelfl";

interface CaseStudiesSectionProps {
  activeScenario: ScenarioId;
  onRunScenario: (scenario: ScenarioId) => void;
}

interface CaseStudy {
  id: ScenarioId;
  badge: string;
  title: string;
  groundTruth: "NO OUTBREAK" | "COORDINATED OUTBREAK";
  isAttack: boolean;
  whatHappens: string;
  expectedCoordinator: string;
  whyItMatters: string;
}

const CASES: CaseStudy[] = [
  {
    id: "A_benign_drift",
    badge: "CASE A",
    title: "Benign Traffic Drift",
    groundTruth: "NO OUTBREAK",
    isAttack: false,
    whatHappens:
      "All 5 IoT networks experience benign traffic shifts. Local detectors stay near their calibrated 1.5% FPR (~2–4 alerts per 200 flows).",
    expectedCoordinator: "CLEAR — Below m_min=8 gate (0% False Escalation Rate)",
    whyItMatters:
      "Proves privacy-preserving corroboration does not amplify routine local false positives into network-wide alarms.",
  },
  {
    id: "B_shared_attack",
    badge: "CASE B",
    title: "Coordinated Shared Attack",
    groundTruth: "COORDINATED OUTBREAK",
    isAttack: true,
    whatHappens:
      "A synchronized DDoS-SYN_Flood / Mirai campaign strikes org_1–org_4 simultaneously across heterogeneous detectors (IF, PCA-SPE, Sparse-AE, Masked-AE).",
    expectedCoordinator: "CORROBORATED — Aligned 8D ECDF tails form a k≥3 clique (cos ≥ 0.72)",
    whyItMatters:
      "Demonstrates cross-architecture corroboration without sharing raw flows or averaging incompatible model weights.",
  },
  {
    id: "C_concurrent_unrelated",
    badge: "CASE C",
    title: "Concurrent Unrelated Attacks",
    groundTruth: "NO OUTBREAK",
    isAttack: false,
    whatHappens:
      "Multiple orgs suffer high-volume local attacks at the exact same time, but from completely different families (DNS Spoofing vs. TCP Flood vs. Recon).",
    expectedCoordinator: "CLEAR — Orthogonal behavioural vectors fail τ_sim (cos < 0.72)",
    whyItMatters:
      "Crucial advantage over Binary Vote: Binary Vote falsely alerts (100% collision), while SentinelFL separates distinct attack geometries.",
  },
  {
    id: "D_unseen_holdout",
    badge: "CASE D",
    title: "Unseen Holdout Zero-Day",
    groundTruth: "COORDINATED OUTBREAK",
    isAttack: true,
    whatHappens:
      "A novel attack family (DDoS-ACK_Fragmentation) never seen during validation or calibration hits multiple IoT networks simultaneously.",
    expectedCoordinator: "CORROBORATED — Shared ECDF tail geometry forms a valid clique",
    whyItMatters:
      "Shows generalization to zero-day outbreaks because ECDF tail profiling relies on benign-only calibration, not attack signatures.",
  },
];

export default function CaseStudiesSection({
  activeScenario,
  onRunScenario,
}: CaseStudiesSectionProps) {
  return (
    <section id="cases" className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="font-mono text-sm font-bold uppercase tracking-wider text-slate-100">
            Understanding Each Case (Evaluation Scenarios A–D)
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Click any case below to load it into the 3D Constellation and run a synchronized epoch.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 md:grid-cols-2 xl:grid-cols-4">
        {CASES.map((c) => {
          const isActive = activeScenario === c.id;
          return (
            <div
              key={c.id}
              className={`glass-panel flex flex-col justify-between rounded-2xl p-5 transition-all ${
                isActive
                  ? c.isAttack
                    ? "border-rose-500/60 bg-rose-950/15 shadow-[0_0_28px_rgba(244,63,94,0.18)]"
                    : "border-sky-400/60 bg-sky-950/20 shadow-[0_0_28px_rgba(56,189,248,0.18)]"
                  : "hover:border-slate-700"
              }`}
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                      c.isAttack
                        ? "bg-rose-500/20 text-rose-300"
                        : "bg-sky-500/20 text-sky-300"
                    }`}
                  >
                    {c.badge}
                  </span>
                  <span
                    className={`flex items-center gap-1 font-mono text-[10px] font-semibold ${
                      c.isAttack ? "text-rose-400" : "text-emerald-400"
                    }`}
                  >
                    {c.isAttack ? (
                      <ShieldAlert className="h-3.5 w-3.5" />
                    ) : (
                      <ShieldCheck className="h-3.5 w-3.5" />
                    )}
                    {c.groundTruth}
                  </span>
                </div>

                <h3 className="text-sm font-semibold text-slate-100">{c.title}</h3>

                <div className="space-y-2 text-xs leading-relaxed text-slate-300">
                  <p>{c.whatHappens}</p>
                  <div className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-2.5">
                    <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold text-slate-400">
                      {c.isAttack ? (
                        <AlertTriangle className="h-3 w-3 text-rose-400" />
                      ) : (
                        <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                      )}
                      EXPECTED VERDICT
                    </div>
                    <p className="mt-1 font-mono text-[11px] text-slate-200">
                      {c.expectedCoordinator}
                    </p>
                  </div>
                  <p className="text-[11px] text-slate-400">
                    <strong className="text-slate-300">Why it matters:</strong> {c.whyItMatters}
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={() => onRunScenario(c.id)}
                className={`mt-4 flex w-full items-center justify-center gap-2 rounded-xl border py-2 font-mono text-xs font-semibold transition ${
                  isActive
                    ? "border-sky-400/70 bg-sky-500/25 text-sky-100"
                    : "border-slate-700/80 bg-slate-900/70 text-slate-200 hover:border-sky-400/50 hover:bg-sky-500/15"
                }`}
              >
                <Play className="h-3.5 w-3.5" />
                {isActive ? "Run Again in 3D" : "Load & Run in 3D"}
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}
