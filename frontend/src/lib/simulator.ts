import type {
  CoordinatorState,
  FlowRecord,
  OrgId,
  OrgNodeState,
  ScenarioId,
} from "@/types/sentinelfl";

export const ORG_IDS: OrgId[] = ["org_1", "org_2", "org_3", "org_4", "org_5"];

export const GROUP_NAMES = [
  "rate_intensity",
  "packet_size",
  "tcp_flags",
  "protocol_mix",
  "inter_arrival",
  "ttl_header",
  "flow_volume",
  "burst_entropy",
];

export const ORG_META: Record<
  OrgId,
  {
    name: string;
    port: number;
    detector: "IF" | "PCA-SPE" | "Sparse-AE" | "Masked-AE";
    detector_full: string;
  }
> = {
  org_1: {
    name: "IoT Network 1 (Org A)",
    port: 8001,
    detector: "IF",
    detector_full: "isolation_forest",
  },
  org_2: {
    name: "IoT Network 2 (Org B)",
    port: 8002,
    detector: "PCA-SPE",
    detector_full: "pca_spe",
  },
  org_3: {
    name: "IoT Network 3 (Org C)",
    port: 8003,
    detector: "Sparse-AE",
    detector_full: "sparse_ae",
  },
  org_4: {
    name: "IoT Network 4 (Org D)",
    port: 8004,
    detector: "Masked-AE",
    detector_full: "masked_ae",
  },
  org_5: {
    name: "IoT Network 5 (Org E)",
    port: 8005,
    detector: "IF",
    detector_full: "isolation_forest",
  },
};

export const SCENARIO_META: Record<
  ScenarioId,
  {
    label: string;
    short: string;
    groundTruth: boolean;
    description: string;
    attackFamily: string;
  }
> = {
  A_benign_drift: {
    label: "Scenario A — Benign Drift",
    short: "A: Benign Drift",
    groundTruth: false,
    description:
      "Elevated benign IoT traffic across all 5 orgs. Local detectors stay near target FPR (1.5%); coordinator must suppress false alarms.",
    attackFamily: "BenignTraffic (Normal + Drift)",
  },
  B_shared_attack: {
    label: "Scenario B — Coordinated Shared Attack",
    short: "B: Shared Attack",
    groundTruth: true,
    description:
      "Synchronized DDoS-SYN_Flood / Mirai-greeth_flood hitting org_1..org_4 simultaneously with aligned 6-group ECDF tail signatures.",
    attackFamily: "DDoS-SYN_Flood & Mirai",
  },
  C_concurrent_unrelated: {
    label: "Scenario C — Concurrent Unrelated Attacks",
    short: "C: Unrelated Attacks",
    groundTruth: false,
    description:
      "Multiple orgs suffer unrelated local attacks (DNS_Spoofing vs TCP_Flood vs Recon). Binary baseline collides; DP-Profile separates orthogonal vectors.",
    attackFamily: "Orthogonal Local Attacks",
  },
  D_unseen_holdout: {
    label: "Scenario D — Unseen Holdout Attack",
    short: "D: Unseen Holdout",
    groundTruth: true,
    description:
      "Zero-day holdout attack family (DDoS-ACK_Fragmentation) never seen in calibration, corroborated via shared behavioural tail geometry.",
    attackFamily: "Holdout Zero-Day",
  },
};

// Deterministic pseudo-random generator (Mulberry32)
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/** Approximate analytic RDP-calibrated Gaussian sigma for sensitivity sqrt(2), delta=1e-5 */
export function approxSigmaForEpsilon(epsilon: number | string): number {
  if (epsilon === "inf" || epsilon === Infinity) return 0;
  const eps = Number(epsilon);
  if (!Number.isFinite(eps) || eps <= 0) return 6.0;
  const lookup: Record<number, number> = {
    0.5: 9.85,
    1.0: 5.12,
    2.0: 2.74,
    5.0: 1.24,
    10.0: 0.71,
  };
  if (lookup[eps] !== undefined) return lookup[eps];
  return Number((5.2 / Math.pow(eps, 0.88)).toFixed(4));
}

function normalizeL2(vec: number[]): number[] {
  const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
  if (norm < 1e-9) return vec.map(() => 0);
  return vec.map((v) => v / norm);
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-9 || nb < 1e-9) return 0;
  return Math.max(-1, Math.min(1, dot / (Math.sqrt(na) * Math.sqrt(nb))));
}

function findMaxClique(
  reportingOrgs: OrgId[],
  simMatrix: (number | null)[][],
  tauSim: number
): { maxCliqueSize: number; cliqueOrgs: OrgId[] } {
  const indices = reportingOrgs.map((id) => ORG_IDS.indexOf(id));
  const n = indices.length;
  if (n === 0) return { maxCliqueSize: 0, cliqueOrgs: [] };

  let best: number[] = [indices[0]];
  // Exact search over <= 5 nodes (2^5 = 32 subsets)
  for (let mask = 1; mask < 1 << n; mask++) {
    const subset: number[] = [];
    for (let b = 0; b < n; b++) {
      if (mask & (1 << b)) subset.push(indices[b]);
    }
    if (subset.length <= best.length) continue;
    let isClique = true;
    for (let i = 0; i < subset.length && isClique; i++) {
      for (let j = i + 1; j < subset.length; j++) {
        const s = simMatrix[subset[i]][subset[j]];
        if (s === null || s < tauSim) {
          isClique = false;
          break;
        }
      }
    }
    if (isClique) best = subset;
  }

  return {
    maxCliqueSize: best.length,
    cliqueOrgs: best.map((idx) => ORG_IDS[idx]),
  };
}

export function createInitialSimState(): CoordinatorState {
  const nodes: OrgNodeState[] = ORG_IDS.map((org_id) => {
    const meta = ORG_META[org_id];
    return {
      org_id,
      name: meta.name,
      display_name: meta.name,
      port: meta.port,
      url: `http://localhost:${meta.port}`,
      detector: meta.detector,
      detector_short: meta.detector,
      detector_full: meta.detector_full,
      status: "idle",
      raw_alerts: 0,
      noisy_count: 0,
      dp_bytes: 72,
      bytes_sent: 72,
      raw_profile: Array(8).fill(0),
      dp_profile: Array(8).fill(0),
      dp_vector_9d: Array(9).fill(0),
      in_clique: false,
      corroborated: false,
      reporting: false,
      online: true,
      total_flows: 200,
      recent_flows: [],
    };
  });

  const orgs = Object.fromEntries(nodes.map((n) => [n.org_id, n])) as Record<
    OrgId,
    OrgNodeState
  >;

  return {
    initialized: true,
    epoch: 0,
    epoch_idx: 0,
    global_epoch_id: 0,
    scenario: "B_shared_attack",
    description:
      "Simulation ready. Click Step Epoch or Auto-Play to run a synchronized 5-organisation epoch.",
    ground_truth_coordinated: false,
    epsilon: 2.0,
    sigma: approxSigmaForEpsilon(2.0),
    k: 3,
    k_clique: 3,
    tau_sim: 0.72,
    m_min: 8.0,
    group_names: GROUP_NAMES,
    decision: {
      corroborated: false,
      ground_truth_coordinated: false,
      corroborated_orgs: [],
      corroborating_edges: [],
      max_clique_size: 0,
      total_dp_bytes: 0,
      summary: "Awaiting first synchronized epoch.",
    },
    baselines: {
      local_only: {
        corroborated: false,
        alerting_orgs: [],
        bytes: 0,
        detail: "No cross-org sharing",
      },
      binary: {
        corroborated: false,
        alerting_orgs: [],
        bytes: 0,
        detail: "Awaiting epoch",
      },
      calibrated_score: {
        corroborated: false,
        alerting_orgs: [],
        bytes: 0,
        detail: "Awaiting epoch",
      },
      dp_profile: {
        corroborated: false,
        alerting_orgs: [],
        bytes: 0,
        detail: "Awaiting epoch",
      },
    },
    orgs,
    nodes,
    pairwise_similarity: ORG_IDS.map(() => ORG_IDS.map(() => null)),
    dp_profile_matrix: ORG_IDS.map(() => Array(8).fill(0)),
    last_updated: null,
  };
}

export function simulateEpoch(params: {
  scenario: ScenarioId;
  epochIdx: number;
  epsilon: number | string;
  k: number;
  tauSim: number;
  mMin?: number;
  seed?: number;
}): CoordinatorState {
  const {
    scenario,
    epochIdx,
    epsilon,
    k,
    tauSim,
    mMin = 8.0,
    seed = 42,
  } = params;

  const sigma = approxSigmaForEpsilon(epsilon);
  const rng = mulberry32(seed * 1009 + epochIdx * 97 + scenario.length * 31);
  const sMeta = SCENARIO_META[scenario];

  // Canonical 8D behavioral signatures per scenario
  const sharedSig = [0.92, 0.25, 0.88, 0.42, 0.81, 0.18, 0.74, 0.65];
  const holdoutSig = [0.76, 0.84, 0.35, 0.72, 0.64, 0.58, 0.69, 0.44];
  const orthogonalSigs: number[][] = [
    [0.95, 0.08, 0.05, 0.12, 0.15, 0.04, 0.2, 0.1],
    [0.08, 0.94, 0.12, 0.06, 0.1, 0.18, 0.08, 0.12],
    [0.1, 0.1, 0.92, 0.08, 0.09, 0.12, 0.15, 0.85],
    [0.06, 0.14, 0.09, 0.95, 0.08, 0.82, 0.07, 0.1],
    [0.12, 0.06, 0.15, 0.08, 0.94, 0.09, 0.88, 0.06],
  ];

  const rawAlertsList: number[] = [];
  const rawProfiles: number[][] = [];
  const dpProfiles: number[][] = [];
  const dpVectors9d: number[][] = [];
  const noisyCounts: number[] = [];

  for (let i = 0; i < ORG_IDS.length; i++) {
    let alerts = Math.round(2 + rng() * 3); // ~1.5% benign FPR on 200 flows
    let baseVec = Array.from({ length: 8 }, () => 0.15 + rng() * 0.25);

    if (scenario === "B_shared_attack") {
      if (i < 4) {
        alerts = Math.round(54 + rng() * 18);
        baseVec = sharedSig.map((v) => Math.max(0, v + (rng() - 0.5) * 0.08));
      }
    } else if (scenario === "C_concurrent_unrelated") {
      if (i < 4) {
        alerts = Math.round(42 + rng() * 20);
        baseVec = orthogonalSigs[i].map((v) =>
          Math.max(0, v + (rng() - 0.5) * 0.06)
        );
      }
    } else if (scenario === "D_unseen_holdout") {
      if (i === 0 || i === 1 || i === 2 || i === 4) {
        alerts = Math.round(46 + rng() * 16);
        baseVec = holdoutSig.map((v) => Math.max(0, v + (rng() - 0.5) * 0.09));
      }
    }

    const normRaw = normalizeL2(baseVec);
    // Sum of alerts * unit-norm profile + Gaussian DP noise
    const rawSum = normRaw.map((v) => v * alerts);
    const noisySum = rawSum.map((v) => Math.max(0, v + gaussianNoise(rng) * sigma));
    const noisyCount = Math.max(0, alerts + gaussianNoise(rng) * sigma);
    const dpNorm = noisySum.map((v) => v / Math.max(noisyCount, mMin));
    const dpVec9 = [...noisySum, noisyCount];

    rawAlertsList.push(alerts);
    rawProfiles.push(normRaw);
    dpProfiles.push(dpNorm);
    dpVectors9d.push(dpVec9);
    noisyCounts.push(Number(noisyCount.toFixed(2)));
  }

  const reportingOrgs: OrgId[] = ORG_IDS.filter(
    (_, idx) => noisyCounts[idx] >= mMin
  );

  const simMatrix: (number | null)[][] = ORG_IDS.map((_, i) =>
    ORG_IDS.map((__, j) => {
      if (i === j) return 1.0;
      const ri = noisyCounts[i] >= mMin;
      const rj = noisyCounts[j] >= mMin;
      if (!ri || !rj) return null;
      return Number(cosineSimilarity(dpProfiles[i], dpProfiles[j]).toFixed(4));
    })
  );

  const { maxCliqueSize, cliqueOrgs } = findMaxClique(
    reportingOrgs,
    simMatrix,
    tauSim
  );
  const corroborated = maxCliqueSize >= k;
  const corroboratedOrgs = corroborated ? cliqueOrgs : [];

  const corroboratingEdges: [string, string, number][] = [];
  for (let i = 0; i < ORG_IDS.length; i++) {
    for (let j = i + 1; j < ORG_IDS.length; j++) {
      const s = simMatrix[i][j];
      if (s !== null && s >= tauSim) {
        corroboratingEdges.push([ORG_IDS[i], ORG_IDS[j], s]);
      }
    }
  }

  const protocols = ["TCP", "UDP", "HTTPS", "DNS", "ICMP"];
  const nodes: OrgNodeState[] = ORG_IDS.map((org_id, idx) => {
    const meta = ORG_META[org_id];
    const inClique = corroboratedOrgs.includes(org_id);
    const isReporting = reportingOrgs.includes(org_id);
    const alerts = rawAlertsList[idx];

    const recentFlows: FlowRecord[] = Array.from({ length: 8 }, (_, fIdx) => {
      const isAlert = fIdx < Math.min(6, Math.ceil((alerts / 200) * 8));
      return {
        idx: epochIdx * 200 + fIdx * 23 + 1,
        protocol: protocols[(idx + fIdx) % protocols.length],
        rate: Number((isAlert ? 850 + rng() * 2400 : 12 + rng() * 65).toFixed(1)),
        packet_size: Math.round(isAlert ? 54 + rng() * 180 : 210 + rng() * 900),
        score: Number((isAlert ? 0.78 + rng() * 0.21 : 0.08 + rng() * 0.32).toFixed(3)),
        alert: isAlert,
        label: isAlert ? sMeta.attackFamily : "BENIGN",
      };
    });

    return {
      org_id,
      name: meta.name,
      display_name: meta.name,
      port: meta.port,
      url: `http://localhost:${meta.port}`,
      detector: meta.detector,
      detector_short: meta.detector,
      detector_full: meta.detector_full,
      status: inClique ? "corroborated" : isReporting ? "reporting" : "benign",
      raw_alerts: alerts,
      noisy_count: noisyCounts[idx],
      dp_bytes: 72,
      bytes_sent: 72,
      raw_profile: rawProfiles[idx],
      dp_profile: dpProfiles[idx],
      dp_vector_9d: dpVectors9d[idx],
      in_clique: inClique,
      corroborated: inClique,
      reporting: isReporting,
      online: true,
      total_flows: 200,
      recent_flows: recentFlows,
    };
  });

  const orgs = Object.fromEntries(nodes.map((n) => [n.org_id, n])) as Record<
    OrgId,
    OrgNodeState
  >;

  const binaryCorroborated = reportingOrgs.length >= k;
  const calScoreCorroborated =
    scenario === "B_shared_attack" && (epsilon === "inf" || Number(epsilon) >= 5);

  const summary = corroborated
    ? `CORROBORATED (${corroboratedOrgs.length}-org clique >= k=${k}): ${corroboratedOrgs.join(", ")}`
    : `NOT CORROBORATED (max clique ${maxCliqueSize} < k=${k}; ${reportingOrgs.length} org(s) passed m_min=${mMin.toFixed(0)} gate)`;

  return {
    initialized: true,
    epoch: epochIdx,
    epoch_idx: epochIdx,
    global_epoch_id: epochIdx,
    scenario,
    description: sMeta.description,
    ground_truth_coordinated: sMeta.groundTruth,
    epsilon,
    sigma: Number(sigma.toFixed(4)),
    k,
    k_clique: k,
    tau_sim: tauSim,
    m_min: mMin,
    group_names: GROUP_NAMES,
    decision: {
      corroborated,
      ground_truth_coordinated: sMeta.groundTruth,
      corroborated_orgs: corroboratedOrgs,
      corroborating_edges: corroboratingEdges,
      max_clique_size: maxCliqueSize,
      total_dp_bytes: 360,
      summary,
    },
    baselines: {
      local_only: {
        corroborated: false,
        alerting_orgs: [],
        bytes: 0,
        detail: "No cross-org coordination (local alerts only)",
      },
      binary: {
        corroborated: binaryCorroborated,
        alerting_orgs: reportingOrgs,
        bytes: 40,
        detail: `${reportingOrgs.length}/5 orgs >= m_min (ignores attack type)`,
      },
      calibrated_score: {
        corroborated: calScoreCorroborated,
        alerting_orgs: calScoreCorroborated ? reportingOrgs : [],
        bytes: 80,
        detail: "tau_score calibrated on benign val",
      },
      dp_profile: {
        corroborated,
        alerting_orgs: corroboratedOrgs,
        bytes: 360,
        detail: `k=${k}, tau_sim=${tauSim.toFixed(2)}, max_clique=${maxCliqueSize}`,
      },
    },
    orgs,
    nodes,
    pairwise_similarity: simMatrix,
    dp_profile_matrix: dpProfiles,
    last_updated: new Date().toISOString(),
  };
}
