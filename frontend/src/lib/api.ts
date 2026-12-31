import type {
  AblationRow,
  BenchmarkRow,
  CoordinatorState,
  OrgNodeState,
  ScenarioId,
} from "@/types/sentinelfl";

export const COORDINATOR_URL =
  process.env.NEXT_PUBLIC_COORDINATOR_URL ?? "http://localhost:8000";

async function fetchWithTimeout(url: string, init?: RequestInit, timeoutMs = 3000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    return res;
  } finally {
    clearTimeout(id);
  }
}

export async function checkCoordinatorOnline(): Promise<boolean> {
  try {
    const res = await fetchWithTimeout(`${COORDINATOR_URL}/api/state`, undefined, 1500);
    return res.ok;
  } catch {
    return false;
  }
}

export async function fetchCoordinatorState(): Promise<CoordinatorState> {
  const res = await fetchWithTimeout(`${COORDINATOR_URL}/api/state`, undefined, 2500);
  if (!res.ok) throw new Error(`Coordinator /api/state returned ${res.status}`);
  return res.json();
}

export async function stepCoordinatorEpoch(params: {
  scenario: ScenarioId;
  epochIdx?: number;
  epsilon: number | string;
  k: number;
  tauSim: number;
}): Promise<CoordinatorState> {
  const res = await fetchWithTimeout(
    `${COORDINATOR_URL}/api/step`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario: params.scenario,
        epoch_idx: params.epochIdx ?? null,
        epsilon: params.epsilon,
        k: params.k,
        tau_sim: params.tauSim,
      }),
    },
    12000
  );
  if (!res.ok) throw new Error(`Coordinator /api/step returned ${res.status}`);
  return res.json();
}

export async function resetCoordinator(): Promise<CoordinatorState> {
  const res = await fetchWithTimeout(
    `${COORDINATOR_URL}/api/reset`,
    { method: "POST" },
    4000
  );
  if (!res.ok) throw new Error(`Coordinator /api/reset returned ${res.status}`);
  return res.json();
}

export async function fetchOrgNodeState(port: number): Promise<OrgNodeState | null> {
  try {
    const res = await fetchWithTimeout(`http://localhost:${port}/api/state`, undefined, 1500);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function fetchLocalResults(): Promise<{
  benchmarks: BenchmarkRow[];
  ablations: AblationRow[];
  datasetAudit: Record<string, unknown> | null;
}> {
  const res = await fetch("/api/results");
  if (!res.ok) {
    return { benchmarks: [], ablations: [], datasetAudit: null };
  }
  return res.json();
}
