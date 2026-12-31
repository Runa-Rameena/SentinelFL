"use client";

import React, { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, Line, OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import type { CoordinatorState, OrgId, OrgNodeState } from "@/types/sentinelfl";

interface Constellation3DProps {
  state: CoordinatorState;
  selectedOrg: OrgId | null;
  onSelectOrg: (orgId: OrgId) => void;
}

const ORG_POSITIONS: Record<OrgId, [number, number, number]> = (() => {
  const radius = 5.6;
  const ids: OrgId[] = ["org_1", "org_2", "org_3", "org_4", "org_5"];
  const map = {} as Record<OrgId, [number, number, number]>;
  ids.forEach((id, idx) => {
    const angle = (idx / ids.length) * Math.PI * 2 - Math.PI / 2;
    const yOffset = Math.sin(idx * 1.4) * 0.55;
    map[id] = [
      Math.cos(angle) * radius,
      yOffset,
      Math.sin(angle) * radius,
    ];
  });
  return map;
})();

function DetectorMesh({
  detector,
  color,
  emissiveIntensity,
  selected,
}: {
  detector: string;
  color: string;
  emissiveIntensity: number;
  selected: boolean;
}) {
  const meshRef = useRef<THREE.Mesh>(null);
  const wireRef = useRef<THREE.Mesh>(null);

  useFrame((_, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += delta * (selected ? 1.1 : 0.45);
      meshRef.current.rotation.x += delta * 0.18;
    }
    if (wireRef.current) {
      wireRef.current.rotation.y -= delta * 0.35;
    }
  });

  const scale = selected ? 1.24 : 1.0;

  return (
    <group scale={scale}>
      <mesh ref={meshRef}>
        {detector === "IF" && <octahedronGeometry args={[0.72, 0]} />}
        {detector === "PCA-SPE" && <torusKnotGeometry args={[0.45, 0.14, 64, 12]} />}
        {detector === "Sparse-AE" && <dodecahedronGeometry args={[0.65, 0]} />}
        {detector === "Masked-AE" && <icosahedronGeometry args={[0.68, 0]} />}
        {!["IF", "PCA-SPE", "Sparse-AE", "Masked-AE"].includes(detector) && (
          <octahedronGeometry args={[0.68, 0]} />
        )}
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={emissiveIntensity}
          roughness={0.22}
          metalness={0.75}
        />
      </mesh>
      <mesh ref={wireRef} scale={1.28}>
        <icosahedronGeometry args={[0.72, 1]} />
        <meshBasicMaterial
          color={color}
          wireframe
          transparent
          opacity={selected ? 0.42 : 0.16}
        />
      </mesh>
    </group>
  );
}

function OrgNode3D({
  node,
  position,
  selected,
  mMin,
  onSelect,
}: {
  node: OrgNodeState;
  position: [number, number, number];
  selected: boolean;
  mMin: number;
  onSelect: () => void;
}) {
  const ringRef = useRef<THREE.Mesh>(null);

  const color = node.in_clique
    ? "#f43f5e"
    : node.reporting
      ? "#f59e0b"
      : node.status === "idle"
        ? "#38bdf8"
        : "#10b981";

  const alertRatio = Math.min(1.6, node.raw_alerts / Math.max(mMin * 4, 1));

  useFrame(({ clock }) => {
    if (ringRef.current) {
      const pulse = 1 + Math.sin(clock.elapsedTime * 3.0 + node.port) * 0.06;
      ringRef.current.scale.setScalar(pulse * (0.95 + alertRatio * 0.35));
    }
  });

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      <DetectorMesh
        detector={node.detector_short}
        color={color}
        emissiveIntensity={node.in_clique ? 1.4 : node.reporting ? 0.95 : 0.45}
        selected={selected}
      />

      {/* Alert Gate Halo Ring */}
      <mesh ref={ringRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.95, 0]}>
        <ringGeometry args={[0.85, 1.02, 40]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={node.reporting || node.in_clique ? 0.72 : 0.25}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Selection outer ring */}
      {selected && (
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.95, 0]}>
          <ringGeometry args={[1.18, 1.26, 48]} />
          <meshBasicMaterial color="#e2e8f0" transparent opacity={0.85} side={THREE.DoubleSide} />
        </mesh>
      )}

      {/* Floating Telemetry Label */}
      <Html
        position={[0, 1.38, 0]}
        center
        distanceFactor={12}
        style={{ pointerEvents: "auto" }}
      >
        <button
          type="button"
          onClick={onSelect}
          className={`group flex flex-col items-center rounded-lg border px-2.5 py-1.5 text-left transition-all ${
            selected
              ? "border-sky-400 bg-slate-950/95 shadow-[0_0_20px_rgba(56,189,248,0.45)]"
              : node.in_clique
                ? "border-rose-500/70 bg-slate-950/90 shadow-[0_0_16px_rgba(244,63,94,0.35)]"
                : node.reporting
                  ? "border-amber-400/60 bg-slate-950/85"
                  : "border-slate-700/80 bg-slate-950/80 hover:border-sky-400/60"
          }`}
        >
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: color }}
            />
            <span className="font-mono text-[11px] font-semibold tracking-wide text-slate-100">
              {node.org_id.toUpperCase()}
            </span>
            <span className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[9px] text-sky-300">
              {node.detector_short}
            </span>
          </div>
          <div className="mt-0.5 flex items-center gap-2 whitespace-nowrap font-mono text-[10px] text-slate-400">
            <span>alerts: <strong className="text-slate-200">{node.raw_alerts}</strong></span>
            <span>·</span>
            <span className="text-cyan-300">72B DP</span>
          </div>
        </button>
      </Html>
    </group>
  );
}

function CoordinatorCore({ state }: { state: CoordinatorState }) {
  const coreRef = useRef<THREE.Mesh>(null);
  const ring1Ref = useRef<THREE.Mesh>(null);
  const ring2Ref = useRef<THREE.Mesh>(null);
  const shockRef = useRef<THREE.Mesh>(null);

  const corroborated = state.decision.corroborated;
  const anyReporting = state.nodes.some((n) => n.reporting);
  const coreColor = corroborated
    ? "#f43f5e"
    : anyReporting
      ? "#f59e0b"
      : "#38bdf8";

  useFrame(({ clock }, delta) => {
    const t = clock.elapsedTime;
    if (coreRef.current) {
      coreRef.current.rotation.y += delta * 0.4;
      coreRef.current.rotation.z += delta * 0.15;
      const s = 1 + Math.sin(t * (corroborated ? 4.5 : 1.8)) * 0.06;
      coreRef.current.scale.setScalar(s);
    }
    if (ring1Ref.current) {
      ring1Ref.current.rotation.z += delta * 0.55;
      ring1Ref.current.rotation.x = Math.PI / 3 + Math.sin(t * 0.5) * 0.15;
    }
    if (ring2Ref.current) {
      ring2Ref.current.rotation.y -= delta * 0.45;
      ring2Ref.current.rotation.z -= delta * 0.25;
    }
    if (shockRef.current) {
      if (corroborated) {
        const wave = (t * 0.9) % 1;
        shockRef.current.scale.setScalar(1 + wave * 3.8);
        const mat = shockRef.current.material as THREE.MeshBasicMaterial;
        mat.opacity = (1 - wave) * 0.55;
      } else {
        const mat = shockRef.current.material as THREE.MeshBasicMaterial;
        mat.opacity = 0;
      }
    }
  });

  return (
    <group position={[0, 0, 0]}>
      <mesh ref={coreRef}>
        <icosahedronGeometry args={[1.05, 1]} />
        <meshStandardMaterial
          color={coreColor}
          emissive={coreColor}
          emissiveIntensity={corroborated ? 1.6 : 0.85}
          roughness={0.18}
          metalness={0.85}
          wireframe={false}
        />
      </mesh>

      <mesh ref={ring1Ref}>
        <torusGeometry args={[1.65, 0.03, 16, 80]} />
        <meshBasicMaterial color={coreColor} transparent opacity={0.65} />
      </mesh>

      <mesh ref={ring2Ref} rotation={[Math.PI / 2.2, 0.4, 0]}>
        <torusGeometry args={[2.05, 0.02, 16, 80]} />
        <meshBasicMaterial color="#38bdf8" transparent opacity={0.35} />
      </mesh>

      <mesh ref={shockRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.5, 0]}>
        <ringGeometry args={[1.2, 1.32, 64]} />
        <meshBasicMaterial color="#f43f5e" transparent opacity={0} side={THREE.DoubleSide} />
      </mesh>

      <Html position={[0, 2.05, 0]} center distanceFactor={12}>
        <div
          className={`flex flex-col items-center rounded-xl border px-3 py-1.5 backdrop-blur-md ${
            corroborated
              ? "border-rose-500/80 bg-rose-950/70 shadow-[0_0_24px_rgba(244,63,94,0.45)]"
              : "border-sky-500/40 bg-slate-950/80"
          }`}
        >
          <span className="font-mono text-[10px] uppercase tracking-widest text-slate-300">
            Central Coordinator (:8000)
          </span>
          <span
            className={`font-mono text-xs font-bold ${
              corroborated ? "text-rose-300" : "text-sky-300"
            }`}
          >
            {corroborated
              ? `OUTBREAK CLIQUE (${state.decision.max_clique_size}/${state.k})`
              : state.epoch === 0
                ? "STANDBY · AWAITING EPOCH"
                : `NO CLIQUE (${state.decision.max_clique_size}/${state.k})`}
          </span>
        </div>
      </Html>
    </group>
  );
}

function DPBeam({
  from,
  active,
  corroborated,
  sigma,
  seedOffset,
}: {
  from: [number, number, number];
  active: boolean;
  corroborated: boolean;
  sigma: number;
  seedOffset: number;
}) {
  const particleRef = useRef<THREE.Mesh>(null);

  const curve = useMemo(() => {
    const start = new THREE.Vector3(...from);
    const end = new THREE.Vector3(0, 0, 0);
    const mid = start.clone().lerp(end, 0.5);
    mid.y += 1.45;
    return new THREE.QuadraticBezierCurve3(start, mid, end);
  }, [from]);

  const points = useMemo(() => curve.getPoints(32), [curve]);

  useFrame(({ clock }) => {
    if (!particleRef.current) return;
    if (!active) {
      particleRef.current.visible = false;
      return;
    }
    particleRef.current.visible = true;
    const t = (clock.elapsedTime * 0.65 + seedOffset * 0.21) % 1;
    const pos = curve.getPoint(t);
    const jitter = Math.min(0.22, sigma * 0.025);
    pos.x += Math.sin(clock.elapsedTime * 18 + seedOffset) * jitter;
    pos.y += Math.cos(clock.elapsedTime * 15 + seedOffset) * jitter;
    particleRef.current.position.copy(pos);
  });

  const color = corroborated ? "#f43f5e" : active ? "#f59e0b" : "#1e293b";

  return (
    <group>
      <Line
        points={points}
        color={color}
        lineWidth={active ? 1.6 : 0.7}
        transparent
        opacity={active ? 0.55 : 0.22}
        dashed={!active}
        dashScale={4}
      />
      <mesh ref={particleRef}>
        <sphereGeometry args={[0.11, 12, 12]} />
        <meshBasicMaterial color={corroborated ? "#fda4af" : "#fde68a"} />
      </mesh>
    </group>
  );
}

function CliqueEdges({
  edges,
  corroboratedOrgs,
}: {
  edges: [string, string, number][];
  corroboratedOrgs: string[];
}) {
  return (
    <group>
      {edges.map(([orgA, orgB, sim]) => {
        const posA = ORG_POSITIONS[orgA as OrgId];
        const posB = ORG_POSITIONS[orgB as OrgId];
        if (!posA || !posB) return null;

        const inActiveClique =
          corroboratedOrgs.includes(orgA) && corroboratedOrgs.includes(orgB);
        const mid: [number, number, number] = [
          (posA[0] + posB[0]) / 2,
          (posA[1] + posB[1]) / 2 + 0.35,
          (posA[2] + posB[2]) / 2,
        ];

        return (
          <group key={`${orgA}-${orgB}`}>
            <Line
              points={[posA, posB]}
              color={inActiveClique ? "#fb7185" : "#38bdf8"}
              lineWidth={inActiveClique ? 3.2 : 1.8}
              transparent
              opacity={inActiveClique ? 0.92 : 0.5}
            />
            <Html position={mid} center distanceFactor={14}>
              <span
                className={`rounded-full border px-1.5 py-0.5 font-mono text-[9px] font-semibold backdrop-blur-sm ${
                  inActiveClique
                    ? "border-rose-400/80 bg-rose-950/90 text-rose-200"
                    : "border-sky-400/50 bg-slate-950/85 text-sky-300"
                }`}
              >
                cos {sim.toFixed(2)}
              </span>
            </Html>
          </group>
        );
      })}
    </group>
  );
}

export default function Constellation3D({
  state,
  selectedOrg,
  onSelectOrg,
}: Constellation3DProps) {
  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-sky-500/20 bg-[#040711]">
      <Canvas camera={{ position: [0, 7.2, 13.8], fov: 44 }} dpr={[1, 2]}>
        <color attach="background" args={["#040711"]} />
        <fog attach="fog" args={["#040711", 16, 34]} />

        <ambientLight intensity={0.45} />
        <pointLight position={[8, 10, 8]} intensity={1.4} color="#38bdf8" />
        <pointLight position={[-8, -6, -8]} intensity={0.8} color="#f43f5e" />

        <Stars radius={45} depth={30} count={1400} factor={2.5} saturation={0.3} fade speed={0.5} />

        {/* Subtle polar floor grid */}
        <gridHelper args={[24, 24, "#0f2942", "#091526"]} position={[0, -1.65, 0]} />

        <CoordinatorCore state={state} />

        {state.nodes.map((node, idx) => {
          const pos = ORG_POSITIONS[node.org_id];
          return (
            <group key={node.org_id}>
              <OrgNode3D
                node={node}
                position={pos}
                selected={selectedOrg === node.org_id}
                mMin={state.m_min}
                onSelect={() => onSelectOrg(node.org_id)}
              />
              <DPBeam
                from={pos}
                active={node.reporting || node.raw_alerts > 0}
                corroborated={node.in_clique}
                sigma={state.sigma}
                seedOffset={idx + 1}
              />
            </group>
          );
        })}

        <CliqueEdges
          edges={state.decision.corroborating_edges}
          corroboratedOrgs={state.decision.corroborated_orgs}
        />

        <OrbitControls
          enablePan={false}
          minDistance={6.5}
          maxDistance={18}
          maxPolarAngle={Math.PI / 2 - 0.05}
          autoRotate
          autoRotateSpeed={0.32}
        />
      </Canvas>

      {/* Bottom-left Legend Overlay */}
      <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/75 px-3 py-1.5 font-mono text-[10px] text-slate-300 backdrop-blur-md">
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-rose-500" /> Corroborated Clique
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-amber-400" /> Reporting (&ge; m_min)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-emerald-400" /> Benign / Below Gate
        </span>
        <span className="text-slate-500">| Drag to orbit · Click node to inspect</span>
      </div>
    </div>
  );
}
