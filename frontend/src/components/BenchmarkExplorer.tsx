"use client";

import React, { useMemo } from "react";
import type { AblationRow, BenchmarkRow } from "@/types/sentinelfl";

interface BenchmarkExplorerProps {
  benchmarks: BenchmarkRow[];
  ablations: AblationRow[];
  activeEpsilon: number | string;
  activeK: number;
}

const EPS_ORDER = ["0.5", "1", "2", "5", "10", "inf"];

export default function BenchmarkExplorer({
  benchmarks,
  ablations,
  activeEpsilon,
  activeK,
}: BenchmarkExplorerProps) {
  const dpProfileCurve = useMemo(() => {
    const filtered = benchmarks.filter(
      (r) =>
        r.baseline === "dp_profile" &&
        Number(r.k) === Number(activeK)
    );
    return EPS_ORDER.map((eps) => {
      const match = filtered.find((r) => String(r.epsilon) === eps);
      return {
        eps,
        recall: Number(match?.coordinated_attack_recall_mean ?? 0),
        fer: Number(match?.benign_drift_fer_mean ?? 0),
        collision: Number(match?.unrelated_collision_rate_mean ?? 0),
      };
    });
  }, [benchmarks, activeK]);

  const hetAblations = useMemo(() => {
    return ablations
      .filter((r) => r.panel === "heterogeneity" || String(r.variant ?? "").includes("model"))
      .slice(0, 4);
  }, [ablations]);

  const w = 360;
  const h = 150;
  const padL = 32;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const toX = (idx: number) =>
    padL + (idx / Math.max(1, EPS_ORDER.length - 1)) * plotW;
  const toY = (val: number) => padT + (1 - Math.min(1, Math.max(0, val))) * plotH;

  const makePath = (vals: number[]) =>
    vals
      .map((v, idx) => `${idx === 0 ? "M" : "L"}${toX(idx).toFixed(1)},${toY(v).toFixed(1)}`)
      .join(" ");

  const activeIdx = EPS_ORDER.indexOf(String(activeEpsilon));

  return (
    <div className="glass-panel flex flex-col gap-4 rounded-2xl p-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Privacy–Utility Observatory (k={activeK})
          </h3>
          <p className="text-[11px] text-slate-400">
            Verified 5-seed CICIoT2023 curves (`results/baseline_comparison.csv`)
          </p>
        </div>
        <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
          ε = {activeEpsilon === "inf" ? "∞" : activeEpsilon}
        </span>
      </div>

      <div className="flex flex-col items-center">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[380px] overflow-visible">
          {[0, 0.5, 1].map((tick) => (
            <g key={tick}>
              <line
                x1={padL}
                y1={toY(tick)}
                x2={w - padR}
                y2={toY(tick)}
                stroke="rgba(148,163,184,0.14)"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 6}
                y={toY(tick)}
                textAnchor="end"
                dominantBaseline="middle"
                className="fill-slate-500 font-mono text-[9px]"
              >
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          ))}

          {activeIdx >= 0 && (
            <line
              x1={toX(activeIdx)}
              y1={padT}
              x2={toX(activeIdx)}
              y2={h - padB}
              stroke="rgba(56,189,248,0.5)"
              strokeWidth={1.5}
              strokeDasharray="3 2"
            />
          )}

          {/* Recall */}
          <path
            d={makePath(dpProfileCurve.map((p) => p.recall))}
            fill="none"
            stroke="#38bdf8"
            strokeWidth={2.2}
          />
          {/* Collision */}
          <path
            d={makePath(dpProfileCurve.map((p) => p.collision))}
            fill="none"
            stroke="#f59e0b"
            strokeWidth={1.8}
            strokeDasharray="4 2"
          />
          {/* Benign FER */}
          <path
            d={makePath(dpProfileCurve.map((p) => p.fer))}
            fill="none"
            stroke="#10b981"
            strokeWidth={1.8}
          />

          {dpProfileCurve.map((pt, idx) => (
            <g key={pt.eps}>
              <circle
                cx={toX(idx)}
                cy={toY(pt.recall)}
                r={idx === activeIdx ? 4.5 : 2.8}
                fill="#38bdf8"
                stroke="#040711"
                strokeWidth={1.2}
              />
              <text
                x={toX(idx)}
                y={h - 8}
                textAnchor="middle"
                className={`font-mono text-[9px] ${
                  idx === activeIdx ? "fill-sky-300 font-bold" : "fill-slate-400"
                }`}
              >
                {pt.eps === "inf" ? "∞" : pt.eps}
              </text>
            </g>
          ))}
        </svg>

        <div className="mt-1 flex flex-wrap items-center justify-center gap-4 font-mono text-[10px] text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 bg-sky-400" /> Coord. Recall
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 border-t-2 border-dashed border-amber-400" /> Collision (C)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 bg-emerald-400" /> Benign FER (A)
          </span>
        </div>
      </div>

      {hetAblations.length > 0 && (
        <div className="border-t border-slate-800/80 pt-3">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Detector Heterogeneity Ablation
          </div>
          <div className="space-y-1.5">
            {hetAblations.map((row, i) => {
              const name = String(row.variant ?? row.detector_config ?? `Variant ${i + 1}`);
              const f1 = Number(row.local_f1_mean ?? 0);
              const recall = Number(row.coordinated_attack_recall_mean ?? 0);
              return (
                <div key={name} className="space-y-0.5 font-mono text-[10px]">
                  <div className="flex justify-between text-slate-300">
                    <span>{name}</span>
                    <span>
                      F1 {(f1 * 100).toFixed(1)}% · Recall {(recall * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-300"
                      style={{ width: `${Math.min(100, f1 * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
