"use client";

import React, { useMemo } from "react";
import type { CoordinatorState, OrgId } from "@/types/sentinelfl";

interface ProfileRadarProps {
  state: CoordinatorState;
  selectedOrg: OrgId | null;
}

const ORG_COLORS: Record<OrgId, string> = {
  org_1: "#38bdf8",
  org_2: "#a78bfa",
  org_3: "#34d399",
  org_4: "#fb7185",
  org_5: "#fbbf24",
};

export default function ProfileRadar({ state, selectedOrg }: ProfileRadarProps) {
  const size = 270;
  const cx = size / 2;
  const cy = size / 2;
  const radius = 92;
  const axes = state.group_names.length > 0 ? state.group_names : [
    "rate_intensity",
    "packet_size",
    "tcp_flags",
    "protocol_mix",
    "inter_arrival",
    "ttl_header",
    "flow_volume",
    "burst_entropy",
  ];

  const activeNode = selectedOrg ? state.orgs[selectedOrg] : null;

  const maxVal = useMemo(() => {
    let m = 0.6;
    if (activeNode) {
      for (const v of activeNode.raw_profile) m = Math.max(m, v);
      for (const v of activeNode.dp_profile) m = Math.max(m, v);
    } else {
      for (const n of state.nodes) {
        for (const v of n.dp_profile) m = Math.max(m, v);
      }
    }
    return Math.min(1.8, Math.max(0.75, m));
  }, [activeNode, state.nodes]);

  const toPoint = (idx: number, val: number) => {
    const angle = (idx / axes.length) * Math.PI * 2 - Math.PI / 2;
    const r = Math.min(1, Math.max(0, val / maxVal)) * radius;
    return [cx + Math.cos(angle) * r, cy + Math.sin(angle) * r] as const;
  };

  const toPolygonPoints = (vec: number[]) =>
    axes
      .map((_, i) => {
        const [x, y] = toPoint(i, vec[i] ?? 0);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <div className="glass-panel flex flex-col rounded-2xl p-4">
      <div className="mb-2 flex items-center justify-between">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Behavioural ECDF Tail Radar
          </h3>
          <p className="text-[11px] text-slate-400">
            {activeNode
              ? `${activeNode.org_id.toUpperCase()} (${activeNode.detector_short}) — Raw vs DP (ε=${state.epsilon})`
              : "All 5 Orgs — DP-Perturbed 8D Profiles"}
          </p>
        </div>
        <span className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-300">
          σ = {state.sigma.toFixed(2)}
        </span>
      </div>

      <div className="flex items-center justify-center">
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="overflow-visible">
          {/* Concentric rings */}
          {[0.25, 0.5, 0.75, 1].map((lvl) => (
            <circle
              key={lvl}
              cx={cx}
              cy={cy}
              r={radius * lvl}
              fill="none"
              stroke="rgba(148, 163, 184, 0.14)"
              strokeDasharray={lvl < 1 ? "3 3" : undefined}
            />
          ))}

          {/* Axis lines and labels */}
          {axes.map((name, i) => {
            const angle = (i / axes.length) * Math.PI * 2 - Math.PI / 2;
            const x2 = cx + Math.cos(angle) * radius;
            const y2 = cy + Math.sin(angle) * radius;
            const lx = cx + Math.cos(angle) * (radius + 20);
            const ly = cy + Math.sin(angle) * (radius + 20);
            return (
              <g key={name}>
                <line
                  x1={cx}
                  y1={cy}
                  x2={x2}
                  y2={y2}
                  stroke="rgba(148, 163, 184, 0.18)"
                />
                <text
                  x={lx}
                  y={ly}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  className="fill-slate-400 font-mono text-[8.5px]"
                >
                  {name.replace("_", " ")}
                </text>
              </g>
            );
          })}

          {activeNode ? (
            <>
              {/* Raw Profile */}
              <polygon
                points={toPolygonPoints(activeNode.raw_profile)}
                fill="rgba(56, 189, 248, 0.14)"
                stroke="#38bdf8"
                strokeWidth={1.8}
                strokeDasharray="4 3"
              />
              {/* DP Profile */}
              <polygon
                points={toPolygonPoints(activeNode.dp_profile)}
                fill="rgba(244, 63, 94, 0.22)"
                stroke="#fb7185"
                strokeWidth={2}
              />
            </>
          ) : (
            state.nodes.map((n) => (
              <polygon
                key={n.org_id}
                points={toPolygonPoints(n.dp_profile)}
                fill={`${ORG_COLORS[n.org_id]}18`}
                stroke={ORG_COLORS[n.org_id]}
                strokeWidth={n.in_clique ? 2.2 : 1.3}
                strokeOpacity={n.reporting ? 0.92 : 0.35}
              />
            ))
          )}
        </svg>
      </div>

      {/* Legend */}
      <div className="mt-1 flex flex-wrap items-center justify-center gap-3 font-mono text-[10px] text-slate-300">
        {activeNode ? (
          <>
            <span className="flex items-center gap-1.5">
              <span className="h-0.5 w-4 border-t-2 border-dashed border-sky-400" />
              Raw Local Profile
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-0.5 w-4 bg-rose-400" />
              DP Release (72B)
            </span>
          </>
        ) : (
          state.nodes.map((n) => (
            <span key={n.org_id} className="flex items-center gap-1">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: ORG_COLORS[n.org_id] }}
              />
              {n.org_id}
            </span>
          ))
        )}
      </div>
    </div>
  );
}
