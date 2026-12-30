# SentinelFL

**Privacy-Preserving Behavioural-Profile Corroboration for Heterogeneous IoT Anomaly Detection**

SentinelFL is a federated-style collaborative anomaly detection framework designed for **5 independent IoT networks / organisations** (`org_1`–`org_5`) running **heterogeneous unsupervised local detectors** across four distinct model families: **Isolation Forest (`IF`)**, **PCA Squared Prediction Error (`PCA-SPE`)**, **Sparse Autoencoder (`Sparse-AE`)**, and **Masked Autoencoder (`Masked-AE`)**.

Because standard parameter-averaging federated learning (`FedAvg`) cannot merge non-parametric tree ensembles with linear subspaces or neural autoencoders—and sharing raw flow logs violates organisational privacy—SentinelFL decouples local detection from cross-organisation corroboration. Each organisation shares only **flow-record-level differentially private (DP) behavioural profiles** per epoch with a Central Coordinator, which detects coordinated multi-organisation attacks via clique corroboration while preserving local autonomy.

---

## Architecture Overview (Stages 1–4)

```mermaid
flowchart LR
    subgraph Orgs["5 Heterogeneous IoT Organisations (Non-IID CICIoT2023)"]
        O1["org_1: IF"]
        O2["org_2: PCA-SPE"]
        O3["org_3: Sparse-AE"]
        O4["org_4: Masked-AE"]
        O5["org_5: IF"]
    end

    S1["Stage 1: Local Unsupervised Detection<br/>(Benign-Only Fit, Target FPR = 0.015)"]
    S2["Stage 2: ECDF Tail Profiling<br/>(6-Group Feature Exceedance Vectors)"]
    S3["Stage 3: Gaussian DP Mechanism<br/>(Flow-Record Clipping + Noise, ε ∈ {0.5..10, ∞})"]
    S4["Stage 4: Central Coordinator<br/>(Cosine Similarity Graph + Clique k ∈ {2, 3})"]

    O1 & O2 & O3 & O4 & O5 --> S1 --> S2 --> S3 --> S4
```

1. **Stage 1 — Heterogeneous Local Detection (`layer2_detectors/`)**: Each organisation trains its own unsupervised detector exclusively on local `BenignTraffic` and calibrates its alert threshold to a target false-positive rate (`target_fpr = 0.015`). Local alerts are never suppressed by the coordinator.
2. **Stage 2 — Unified Post-Detection Behavioural Profiling (`layer3_profiling/`)**: Flagged flows are mapped onto a model-agnostic behavioural space using benign Empirical Cumulative Distribution Function (ECDF) tail probabilities across 6 protocol/traffic feature groups (`rate_intensity`, `packet_size`, `tcp_flags`, `protocol_mix`, `inter_arrival`, `ttl_header`).
3. **Stage 3 — Flow-Record-Level Gaussian Differential Privacy (`layer4_privacy/`)**: Per-epoch behavioural evidence is bounded (`l2_clip`), averaged with minimum-support gating (`m_min = 8.0`), and perturbed with calibrated Gaussian noise for $(\varepsilon, \delta)$-DP.
4. **Stage 4 — Central Coordinator Corroboration (`layer5_corroboration/`)**: The coordinator computes pairwise cosine similarity between noisy organisational profiles (threshold `tau_sim`) and raises a coordinated outbreak alert when a clique of size $\ge k$ agrees.

---

## 7-Layer Modular Directory Structure

```text
.
├── data/
│   └── dataset_audit.json                 # Audited CICIoT2023 class distribution metadata
├── results/
│   ├── ablation_comparison.csv            # Multi-seed ablation summary table (22 variants)
│   ├── ablation_summary.json              # Full ablation config & per-seed metrics
│   ├── baseline_comparison.csv            # Baseline vs. DP-Profile comparison (40 rows)
│   └── experiment_summary.json            # Benchmark suite summary
├── scripts/
│   ├── prepare_dataset.py                 # Memory-safe streaming audit & 400k stratified sample
│   ├── run_experiments.py                 # Multi-seed baseline benchmark runner
│   └── run_ablations.py                   # Multi-seed panel ablation runner
├── src/sentinelfl/
│   ├── layer1_data/                       # Schema, log1p + variance-floor preprocessing, K-Means non-IID partitioner, epoch stream
│   ├── layer2_detectors/                  # BaseOrgDetector, IsolationForest, PCA-SPE, Sparse-AE, Masked-AE
│   ├── layer3_profiling/                  # ECDF tail profiler (6 feature groups)
│   ├── layer4_privacy/                    # Flow-record-level Gaussian DP mechanism
│   ├── layer5_corroboration/              # Similarity graph, clique detector, binary/calibrated-score baselines
│   ├── layer6_evaluation/                 # Tier 1 & Tier 2 metrics and ablation harness
│   ├── layer7_network/                    # FastAPI Coordinator & Org Node HTTP services
│   └── *.py                               # Backward-compatible module shims
├── tests/                                 # Unit & integration test suite (28 tests)
├── run_network.py                         # 6-node local HTTP network launcher (1 Coordinator + 5 Orgs)
├── SentinelFL_Teammate_Guide.md           # Technical reference & onboarding guide
├── SentinelFL_Teammate_Guide.pdf          # PDF technical reference
└── SentinelFL_Proposal.pptx               # Project proposal deck
```

> **Note:** Frontend UI pages (`src/sentinelfl/web/` and `app.py`) as well as raw/generated dataset archives (`CIC_IOT_Dataset2023/`, `data/ciciot2023_sample.csv.gz`, `data/ciciot2023_partitions.npz`, `*.zip`) are intentionally excluded from version control via `.gitignore`.

---

## Quickstart & Reproducibility

### 1. Install Dependencies

```bash
pip install numpy pandas scikit-learn scipy torch fastapi uvicorn httpx pydantic
```

### 2. Prepare the UNB CICIoT2023 Dataset

Download the official UNB `CICIoT2023` `MERGED_CSV/` directory and place it at:

```text
CIC_IOT_Dataset2023/MERGED_CSV/Merged01.csv ... Merged63.csv
```

Then run the streaming dataset preparation script (safe for 8 GB RAM; processes one chunk at a time in `float32` to produce `data/ciciot2023_sample.csv.gz` and `data/dataset_audit.json`):

```bash
python scripts/prepare_dataset.py
```

### 3. Run Benchmarks, Ablations, and Tests

```bash
# Multi-seed baseline comparison (outputs results/baseline_comparison.csv & experiment_summary.json)
python scripts/run_experiments.py

# Multi-seed panel ablations (outputs results/ablation_comparison.csv & ablation_summary.json)
python scripts/run_ablations.py

# Run full unit & integration test suite (28/28 tests)
python -m unittest discover -s tests -p "test_*.py" -v
```

### 4. Launch the 6-Node HTTP Simulation (Optional)

```bash
python run_network.py
```

---

## Verified Key Results

All metrics below are reported directly from `results/baseline_comparison.csv` and `results/ablation_comparison.csv` / `results/ablation_summary.json` (5 seeds: `42–46`, `epoch_size = 200`, `4` epochs/scenario, `target_fpr = 0.015`).

### Baseline Comparison (`k = 3`, Classical 2-Model Config)

| Baseline | $\varepsilon$ | Bytes / Epoch | Coord. Attack Recall | Shared Attack Recall (B) | Holdout Recall (D) | Benign Drift FER (A) | Unrelated Collision Rate (C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `local_only` | $\infty$ | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `binary` | 2.0 | 40 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| `calibrated_score` | 2.0 | 80 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `dp_profile` | 2.0 | 360 | 0.200 | 0.250 | 0.150 | 0.000 | 0.400 |
| `dp_profile` | 5.0 | 360 | 0.950 | 1.000 | 0.900 | 0.000 | 1.000 |
| `dp_profile` | 10.0 | 360 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| `profile_nondp` | $\infty$ | 360 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |

### Panel Ablations (`results/ablation_comparison.csv`)

1. **Detector Heterogeneity** ($\varepsilon = 2.0, k = 3$):
   - `classical_2model` (`IF` + `PCA-SPE`): Local F1 = **0.852**, Coord. Recall = **0.200**, Benign Drift FER = **0.000**
   - `neural_ae_2model` (`Sparse-AE` + `Masked-AE`): Local F1 = **0.884**, Coord. Recall = **0.425**, Benign Drift FER = **0.000**
   - `full_4model` (`IF` + `PCA-SPE` + `Sparse-AE` + `Masked-AE`): Local F1 = **0.858**, Coord. Recall = **0.300**, Benign Drift FER = **0.000**
2. **Privacy Budget Sweep** (`full_4model`, $k = 3$):
   - $\varepsilon = 2.0$: Coord. Recall = **0.300**, Benign Drift FER = **0.000**
   - $\varepsilon = 5.0$: Coord. Recall = **0.925**, Shared Recall (B) = **1.000**, Holdout Recall (D) = **0.850**, Benign Drift FER = **0.000**
   - $\varepsilon = 10.0$: Coord. Recall = **1.000**, Benign Drift FER = **0.000**
3. **Clique Size & Similarity Threshold** (`full_4model`, $\varepsilon = 2.0$):
   - `k=2, tau=0.65`: Coord. Recall = **1.000**, Benign Drift FER = **0.050**, Collision Rate (C) = **0.050**
   - `k=3, tau=0.65`: Coord. Recall = **0.925**, Benign Drift FER = **0.000**, Collision Rate (C) = **0.000**
   - `k=3, tau=0.80`: Coord. Recall = **0.700**, Benign Drift FER = **0.000**, Collision Rate (C) = **0.000**
4. **Benign Training Contamination** (`full_4model`, $\varepsilon = 2.0, k = 3$):
   - `0%` contamination: Local F1 = **0.858**, Local FPR = **0.015**, Benign Drift FER = **0.000**
   - `2%` contamination: Local F1 = **0.844**, Local FPR = **0.017**, Benign Drift FER = **0.000**
   - `5%` contamination: Local F1 = **0.795**, Local FPR = **0.016**, Benign Drift FER = **0.050**

---

## Documentation

- **Technical Reference & Onboarding Guide**: [SentinelFL_Teammate_Guide.pdf](SentinelFL_Teammate_Guide.pdf) ([Markdown version](SentinelFL_Teammate_Guide.md))
- **Project Proposal Presentation**: [SentinelFL_Proposal.pptx](SentinelFL_Proposal.pptx)
