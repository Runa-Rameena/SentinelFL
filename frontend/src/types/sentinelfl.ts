export type ScenarioId =
  | "A_benign_drift"
  | "B_shared_attack"
  | "C_concurrent_unrelated"
  | "D_unseen_holdout";

export type OrgId = "org_1" | "org_2" | "org_3" | "org_4" | "org_5";

export type DetectorShort = "IF" | "PCA-SPE" | "Sparse-AE" | "Masked-AE";

export interface OrgNodeState {
  org_id: OrgId;
  name: string;
  display_name: string;
  port: number;
  url: string;
  detector: DetectorShort | string;
  detector_short: DetectorShort | string;
  detector_full: string;
  status: "idle" | "benign" | "reporting" | "corroborated";
  raw_alerts: number;
  noisy_count: number;
  dp_bytes: number;
  bytes_sent: number;
  raw_profile: number[];
  dp_profile: number[];
  dp_vector_9d: number[];
  in_clique: boolean;
  corroborated: boolean;
  reporting: boolean;
  online: boolean;
  total_flows?: number;
  recent_flows?: FlowRecord[];
}

export interface FlowRecord {
  idx?: number;
  protocol: string;
  rate: number;
  packet_size: number;
  score: number;
  alert: boolean;
  label?: string;
}

export interface BaselineVerdict {
  corroborated: boolean;
  alerting_orgs: string[];
  bytes: number;
  detail: string;
}

export interface CoordinatorDecisionState {
  corroborated: boolean;
  ground_truth_coordinated: boolean;
  corroborated_orgs: string[];
  corroborating_edges: [string, string, number][];
  max_clique_size: number;
  total_dp_bytes: number;
  summary: string;
}

export interface CoordinatorState {
  initialized: boolean;
  epoch: number;
  epoch_idx: number;
  global_epoch_id: number;
  scenario: ScenarioId;
  description: string;
  ground_truth_coordinated: boolean;
  epsilon: number | string;
  sigma: number;
  k: number;
  k_clique: number;
  tau_sim: number;
  m_min: number;
  group_names: string[];
  decision: CoordinatorDecisionState;
  baselines: {
    local_only: BaselineVerdict;
    binary: BaselineVerdict;
    calibrated_score: BaselineVerdict;
    dp_profile: BaselineVerdict;
  };
  orgs: Record<OrgId, OrgNodeState>;
  nodes: OrgNodeState[];
  pairwise_similarity: (number | null)[][];
  dp_profile_matrix: number[][];
  last_updated: string | null;
}

export interface BenchmarkRow {
  baseline: string;
  epsilon: number | string;
  k: number;
  bytes_per_epoch?: number;
  local_f1_mean?: number;
  local_fpr_mean?: number;
  coordinated_attack_recall_mean?: number;
  shared_attack_recall_mean?: number;
  holdout_recall_mean?: number;
  benign_drift_fer_mean?: number;
  unrelated_collision_rate_mean?: number;
  [key: string]: string | number | undefined;
}

export interface AblationRow {
  variant?: string;
  panel?: string;
  detector_config?: string;
  epsilon?: number | string;
  k?: number;
  tau_sim?: number;
  contamination?: number;
  local_f1_mean?: number;
  local_fpr_mean?: number;
  coordinated_attack_recall_mean?: number;
  shared_attack_recall_mean?: number;
  holdout_recall_mean?: number;
  benign_drift_fer_mean?: number;
  unrelated_collision_rate_mean?: number;
  [key: string]: string | number | undefined;
}

export interface EpochHistoryEntry {
  epoch: number;
  scenario: ScenarioId;
  epsilon: number | string;
  k: number;
  corroborated: boolean;
  ground_truth: boolean;
  max_clique: number;
  dp_bytes: number;
  reporting_count: number;
  corroborated_orgs: string[];
}
