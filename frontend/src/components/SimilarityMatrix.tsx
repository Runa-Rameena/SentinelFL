"use client";

import React from "react";
import type { CoordinatorState, OrgId } from "@/types/sentinelfl";

interface SimilarityMatrixProps {
  state: CoordinatorState;
  selectedOrg: OrgId | null;
  onSelectOrg: (orgId: OrgId) => void;
}

export default function SimilarityMatrix({
  state,
  selectedOrg,
  onSelectOrg,
}: SimilarityMatrixProps) {
  const orgIds = state.nodes.map((n) => n.org_id);
  const corroboratedSet = new Set(state.decision.corroborated_orgs);

  const cellColor = (val: number | null, isDiag: boolean, bothInClique: boolean) => {
    if (isDiag) return "bg-slate-800/80 text-slate-400 border-slate-700/60";
    if (val === null) return "bg-slate-900/50 text-slate-600 border-slate-800/40";
    if (bothInClique && val >= state.tau_sim) {
      return "bg-rose-500/30 text-rose-200 border-rose-400/70 shadow-[inset_0_0_12px_rgba(244,63,94,0.3)]";
    }
    if (val >= state.tau_sim) {
      return "bg-amber-500/25 text-amber-200 border-amber-400/60";
    }
    if (val >= 0.4) {
      return "bg-sky-500/15 text-sky-300 border-sky-500/30";
    }
    return "bg-slate-900/80 text-slate-400 border-slate-800/60";
  };

  return (
    <div className="glass-panel flex flex-col rounded-2xl p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            5×5 Cosine Similarity Matrix
          </h3>
          <p className="text-[11px] text-slate-400">
            Threshold τ_sim = {state.tau_sim.toFixed(2)} · Clique k = {state.k}
          </p>
        </div>
        <span
          className={`rounded-md border px-2 py-0.5 font-mono text-[10px] ${
            state.decision.corroborated
              ? "border-rose-500/50 bg-rose-500/15 text-rose-300"
              : "border-slate-700 bg-slate-800/70 text-slate-300"
          }`}
        >
          max clique: {state.decision.max_clique_size}
        </span>
      </div>

      <div className="grid grid-cols-6 gap-1.5 font-mono text-[10px]">
        <div />
        {orgIds.map((id) => (
          <button
            key={`col-${id}`}
            type="button"
            onClick={() => onSelectOrg(id)}
            className={`rounded py-1 text-center font-semibold transition ${
              selectedOrg === id
                ? "bg-sky-500/25 text-sky-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            {id.replace("org_", "O")}
          </button>
        ))}

        {orgIds.map((rowId, i) => (
          <React.Fragment key={`row-${rowId}`}>
            <button
              type="button"
              onClick={() => onSelectOrg(rowId)}
              className={`flex items-center justify-center rounded font-semibold transition ${
                selectedOrg === rowId
                  ? "bg-sky-500/25 text-sky-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {rowId.replace("org_", "O")}
            </button>
            {orgIds.map((colId, j) => {
              const val = state.pairwise_similarity?.[i]?.[j] ?? null;
              const isDiag = i === j;
              const bothInClique =
                corroboratedSet.has(rowId) && corroboratedSet.has(colId);
              return (
                <div
                  key={`${rowId}-${colId}`}
                  title={`${rowId} ↔ ${colId}: ${val === null ? "Below m_min gate" : val.toFixed(3)}`}
                  className={`flex h-9 items-center justify-center rounded-md border text-[10px] font-medium transition ${cellColor(
                    val,
                    isDiag,
                    bothInClique
                  )}`}
                >
                  {isDiag ? "1.00" : val === null ? "—" : val.toFixed(2)}
                </div>
              );
            })}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}
