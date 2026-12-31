"use client";

import React from "react";
import type { CoordinatorState } from "@/types/sentinelfl";

interface BaselineRaceProps {
  state: CoordinatorState;
}

export default function BaselineRace({ state }: BaselineRaceProps) {
  const gt = state.ground_truth_coordinated;
  const rows = [
    {
      key: "local_only",
      label: "Local Only",
      data: state.baselines.local_only,
      accent: "text-slate-400",
    },
    {
      key: "binary",
      label: "Binary Vote",
      data: state.baselines.binary,
      accent: "text-amber-300",
    },
    {
      key: "calibrated_score",
      label: "Calibrated Score",
      data: state.baselines.calibrated_score,
      accent: "text-violet-300",
    },
    {
      key: "dp_profile",
      label: "SentinelFL DP-Profile",
      data: state.baselines.dp_profile,
      accent: "text-sky-300",
      highlight: true,
    },
  ];

  return (
    <div className="glass-panel flex flex-col rounded-2xl p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            4-Baseline Coordinator Race
          </h3>
          <p className="text-[11px] text-slate-400">
            Ground Truth:{" "}
            <span className={gt ? "font-semibold text-rose-400" : "font-semibold text-emerald-400"}>
              {gt ? "COORDINATED ATTACK" : "NO COORDINATED ATTACK"}
            </span>
          </p>
        </div>
      </div>

      <div className="space-y-2">
        {rows.map((r) => {
          const correct =
            state.epoch === 0 ? null : r.data.corroborated === gt;
          return (
            <div
              key={r.key}
              className={`rounded-xl border px-3 py-2 transition ${
                r.highlight
                  ? "border-sky-500/45 bg-sky-950/25"
                  : "border-slate-800/80 bg-slate-900/50"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className={`text-xs font-semibold ${r.accent}`}>{r.label}</span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
                    {r.data.bytes} B/ep
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span
                    className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                      r.data.corroborated
                        ? "bg-rose-500/20 text-rose-300"
                        : "bg-emerald-500/15 text-emerald-300"
                    }`}
                  >
                    {r.data.corroborated ? "ALERT" : "CLEAR"}
                  </span>
                  {correct !== null && (
                    <span
                      className={`font-mono text-[10px] font-bold ${
                        correct ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {correct ? "✓" : "✗"}
                    </span>
                  )}
                </div>
              </div>
              <p className="mt-1 truncate font-mono text-[10px] text-slate-400">
                {r.data.detail || "—"}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
}
