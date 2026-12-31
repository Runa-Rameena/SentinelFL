"use client";

import React from "react";
import { ShieldAlert, Cpu, Activity, Lock } from "lucide-react";
import type { OrgNodeState } from "@/types/sentinelfl";

interface OrgInspectorDrawerProps {
  node: OrgNodeState | null;
  groupNames: string[];
  mMin: number;
  onClearSelection: () => void;
}

export default function OrgInspectorDrawer({
  node,
  groupNames,
  mMin,
  onClearSelection,
}: OrgInspectorDrawerProps) {
  if (!node) {
    return (
      <div className="glass-panel flex flex-col items-center justify-center rounded-2xl p-6 text-center">
        <Cpu className="mb-2 h-6 w-6 text-sky-400/70" />
        <p className="text-xs font-medium text-slate-200">
          Select any 3D Org Node to inspect its local detector &amp; 9D DP packet
        </p>
        <p className="mt-1 text-[11px] text-slate-400">
          Raw flow logs never leave the node; only 72 bytes of DP-perturbed ECDF evidence are transmitted.
        </p>
      </div>
    );
  }

  return (
    <div className="glass-panel flex flex-col gap-3 rounded-2xl p-4">
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-sm font-bold text-slate-100">
              {node.org_id.toUpperCase()}
            </span>
            <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
              {node.detector_short}
            </span>
            <span className="font-mono text-[10px] text-slate-400">:{node.port}</span>
          </div>
          <p className="text-[11px] text-slate-400">{node.display_name}</p>
        </div>
        <button
          type="button"
          onClick={onClearSelection}
          className="rounded-md border border-slate-700 px-2 py-0.5 font-mono text-[10px] text-slate-300 hover:border-sky-400 hover:text-sky-300"
        >
          View All 5
        </button>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-3 gap-2 font-mono">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
          <div className="flex items-center gap-1 text-[10px] text-slate-400">
            <ShieldAlert className="h-3 w-3 text-amber-400" /> Local Alerts
          </div>
          <div className="mt-0.5 text-sm font-bold text-slate-100">
            {node.raw_alerts} <span className="text-[10px] font-normal text-slate-500">/ 200</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
          <div className="flex items-center gap-1 text-[10px] text-slate-400">
            <Activity className="h-3 w-3 text-sky-400" /> Noisy Count
          </div>
          <div className="mt-0.5 text-sm font-bold text-slate-100">
            {node.noisy_count.toFixed(1)}{" "}
            <span className="text-[10px] font-normal text-slate-500">
              ({node.noisy_count >= mMin ? "≥ m_min" : "< m_min"})
            </span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
          <div className="flex items-center gap-1 text-[10px] text-slate-400">
            <Lock className="h-3 w-3 text-emerald-400" /> Egress Size
          </div>
          <div className="mt-0.5 text-sm font-bold text-cyan-300">{node.dp_bytes} B</div>
        </div>
      </div>

      {/* 8D DP Vector Bars */}
      <div>
        <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
          <span>9D DP Packet (8 Behavioural Dims + Noisy Count)</span>
          <span className="text-cyan-300">float64 × 9</span>
        </div>
        <div className="grid grid-cols-4 gap-1.5">
          {node.dp_profile.slice(0, 8).map((val, idx) => (
            <div
              key={groupNames[idx] ?? idx}
              className="rounded-lg border border-slate-800/80 bg-slate-900/60 px-2 py-1"
            >
              <div className="truncate font-mono text-[9px] text-slate-400">
                {(groupNames[idx] ?? `d${idx}`).replace("_", " ")}
              </div>
              <div className="font-mono text-[11px] font-semibold text-slate-200">
                {val.toFixed(3)}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Recent Local Flows (Isolated) */}
      {node.recent_flows && node.recent_flows.length > 0 && (
        <div>
          <div className="mb-1 font-mono text-[10px] text-slate-400">
            Local Flow Telemetry (Isolated — Never Shared)
          </div>
          <div className="max-h-36 overflow-y-auto rounded-xl border border-slate-800/80 bg-slate-950/70">
            <table className="w-full text-left font-mono text-[10px]">
              <thead className="sticky top-0 bg-slate-900 text-slate-400">
                <tr>
                  <th className="px-2 py-1">Proto</th>
                  <th className="px-2 py-1">Rate</th>
                  <th className="px-2 py-1">Pkt</th>
                  <th className="px-2 py-1">Score</th>
                  <th className="px-2 py-1">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {node.recent_flows.map((f, i) => (
                  <tr key={i} className="hover:bg-slate-900/60">
                    <td className="px-2 py-1 text-slate-300">{f.protocol}</td>
                    <td className="px-2 py-1 text-slate-300">{f.rate}</td>
                    <td className="px-2 py-1 text-slate-400">{f.packet_size}</td>
                    <td className="px-2 py-1 text-sky-300">{f.score.toFixed(3)}</td>
                    <td className="px-2 py-1">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[9px] ${
                          f.alert
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {f.alert ? "ALERT" : "BENIGN"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
