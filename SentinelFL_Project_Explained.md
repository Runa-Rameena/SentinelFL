# SentinelFL — Complete Technical & Conceptual Guide

This document answers all 7 of your questions about how **SentinelFL** works under the hood, why it is designed this way, and how to test and explain it.

---

## 1. How are `IF`, `PCA-SPE`, `Sparse-AE`, and `Masked-AE` assigned to nodes? (Why `2 + 3` vs. `4-Model`?)

There are **two configurations** in the codebase:

1. **Original `2 + 3` Classical Baseline (`ORG_DETECTORS` in `layer1_data/non_iid_partitioner.py`)**:
   Used in the baseline benchmark (`scripts/run_experiments.py` / `results/baseline_comparison.csv`):
   - `org_1`, `org_2`, `org_3` → **Isolation Forest (`isolation_forest`)** (3 nodes)
   - `org_4`, `org_5` → **PCA Squared Prediction Error (`pca_spe`)** (2 nodes)

2. **Live 4-Model Heterogeneous Mix (`ORG_DETECTOR_MAP` in `layer7_network/org_node_service.py`)**:
   Used by `run_network.py` and the live 6-node HTTP network (`:8001`–`:8005`):
   - `org_1` (`:8001`) → **`if`** (Isolation Forest)
   - `org_2` (`:8002`) → **`pca`** (PCA-SPE)
   - `org_3` (`:8003`) → **`sparse_ae`** (Sparse Autoencoder)
   - `org_4` (`:8004`) → **`masked_ae`** (Masked Autoencoder)
   - `org_5` (`:8005`) → **`if`** (Isolation Forest)

**How assignment works:**
- At startup, `get_org_detector_map()` in `org_node_service.py` reads the default `ORG_DETECTOR_MAP` (or overrides it via the `ORG_DETECTOR_MAP` environment variable, e.g. `ORG_DETECTOR_MAP='{"org_1":"if",...}' python run_network.py`).
- Each node instantiates its detector via `create_detector(kind=..., target_fpr=0.015, org_id=...)` in `layer2_detectors/__init__.py`.
- In `layer6_evaluation/ablations.py`, you can also compare `classical_2model` (`2+3` IF/PCA), `neural_ae_2model` (Sparse-AE + Masked-AE), and `full_4model` (all 4 families).

---

## 2. What is the Novelty Compared to Standard `FedAvg`? (Which Layers Are Modified?)

Standard Federated Learning (**`FedAvg`**) averages model weights across clients:
$$w_{\text{global}} = \sum_{i} \frac{n_i}{N} w_i$$
**Why `FedAvg` fails here:**
- You **cannot average** the parameters of a tree ensemble (`IsolationForest`), a linear PCA subspace (`PCA-SPE`), and a PyTorch neural autoencoder (`Sparse-AE` / `Masked-AE`)—their parameter spaces are completely incompatible.
- Even if all orgs used neural nets, sharing weights across non-IID IoT networks leaks local traffic structure and degrades local detection.

**What SentinelFL does newly (the core novelty across Layers 2–5):**
1. **Layer 2 (`layer2_detectors/`) — Full Local Autonomy**: Each org trains its own heterogeneous detector **only on local benign traffic** (`BenignTraffic`) and calibrates its threshold to `target_fpr = 0.015`. Weights are **never** shared or averaged.
2. **Layer 3 (`layer3_profiling/ecdf_tail_profiler.py`) — Model-Agnostic Behavioural Space**: Instead of sharing model weights or raw flows, any flow flagged by any detector is mapped onto a unified **8D ECDF tail exceedance vector** across 8 protocol/traffic feature groups (`Rate`, `Packet Size`, `Timing`, `TCP Flags`, `Flag Counts`, `Network/Transport Protocol`, `Application Protocol`, `Aggregate/Correlation Stats`).
3. **Layer 4 (`layer4_privacy/gaussian_dp.py`) — Fixed 72-Byte Flow-Record-Level DP**: Every org releases a **9D `float64` vector (72 bytes)** every epoch (8D profile sum + 1D noisy alert count), calibrated with analytical Rényi Differential Privacy (`SENSITIVITY_L2 = sqrt(2)`, `delta = 1e-5`)—even when 0 alerts occur (preventing silence-based inference).
4. **Layer 5 (`layer5_corroboration/`) — Similarity Graph & $k$-Clique Corroboration**: The Central Coordinator gates orgs by `noisy_count >= m_min` (`8.0`), computes **pairwise cosine similarity** between noisy 8D profiles, and triggers a coordinated outbreak alert only when a **clique of size $\ge k$** agrees at similarity $\ge \tau_{\text{sim}}$.

---

## 3. What is the Use of Simulation Mode vs. Live Mode?

1. **In the UI (`SIMULATION` vs `LIVE :8000`)**:
   - **LIVE `:8000` Mode**: Connects to the 6 real FastAPI processes (`run_network.py`) running on `localhost:8000`–`8005` over real HTTP JSON, executing PyTorch/scikit-learn detectors on the real CICIoT2023 dataset (`data/ciciot2023_sample.csv.gz`).
   - **SIMULATION Mode**: A deterministic mathematical fallback (`frontend/src/lib/simulator.ts`) that runs inside the browser when `:8000` is offline, using the same 8D profile geometry, Gaussian DP noise calibration ($\sigma(\varepsilon)$), and exact $k$-clique solver so the project can be demonstrated and understood on any machine without starting the 6-node Python cluster.

2. **Why the Project Evaluates 4 Simulated Scenarios (`layer1_data/epoch_stream.py`)**:
   - **Scenario A (`Benign Drift`)**: Tests that normal traffic spikes don't cause false network-wide alarms (`0.000` False Escalation Rate).
   - **Scenario B (`Shared Attack`)**: Tests that a coordinated attack (e.g. `MIRAI-UDPPLAIN` or `DDOS-SYN_FLOOD`) is corroborated across heterogeneous detectors.
   - **Scenario C (`Concurrent Unrelated Attacks`)**: Proves why `Binary Vote` fails (100% false collision when orgs suffer *different* local attacks simultaneously), whereas `SentinelFL` separates orthogonal behavioural vectors.
   - **Scenario D (`Unseen Holdout`)**: Tests zero-day generalization on attack families never seen during calibration.

---

## 4. What do `Sparse-AE` and `Masked-AE` Do on Top of `IF` and `PCA-SPE`?

Each of the 4 detector families catches different geometric anomaly patterns in IoT traffic:

| Detector | Model Family | How It Works | What It Adds |
| :--- | :--- | :--- | :--- |
| **`IF`** (`isolation_forest.py`) | Tree Ensemble | Isolates points via random axis-aligned splits; shorter paths = anomalies. | Fast, non-parametric outlier detection; strong on extreme rate/size spikes. |
| **`PCA-SPE`** (`pca_spe.py`) | Linear Subspace | Projects flows onto top benign principal components and measures Squared Prediction Error. | Captures linear correlation breaks across features. |
| **`Sparse-AE`** (`sparse_ae.py`) | Neural Autoencoder (L1) | PyTorch autoencoder (`input → 16 ReLU → input`) trained with **MSE + $\lambda \cdot \|h\|_1$ L1 sparsity penalty** on hidden activations. | Learns **non-linear** benign manifolds while forcing a sparse latent representation, improving local F1 (`0.884` in neural 2-model ablation vs `0.852` classical). |
| **`Masked-AE`** (`masked_ae.py`) | Self-Supervised Masked AE | PyTorch autoencoder (`input → 24 ReLU → input`) that **randomly masks 25% of input features (`p_mask = 0.25`)** during benign training and reconstructs the full vector. | Forces the network to learn **cross-feature dependencies** (e.g., inferring missing TCP flag counts from packet size & protocol), making it sensitive to subtle protocol-spoofing anomalies. |

---

## 5. How Does Federated Learning Work Here?

Instead of **Parameter-Space Federated Learning** (`FedAvg`), SentinelFL performs **Output/Behavioural-Space Federated Corroboration**:
1. **Local Training (No Data Leaves Node)**: Each org fits its local detector + benign ECDF profiler on its own non-IID `train` and `val` splits.
2. **Epoch Inference**: On each 200-flow epoch, each org scores its flows locally and flags anomalies.
3. **Privacy-Preserving Summary**: Flagged flows are mapped to the 8D ECDF tail space, summed, clipped (`SENSITIVITY_L2 = sqrt(2)`), and perturbed with Gaussian DP noise $\mathcal{N}(0, \sigma^2 I_9)$.
4. **Federated Aggregation at Coordinator (`:8000`)**: The Coordinator receives **only 72 bytes per org per epoch** (`dp_vector_9d`), builds the 5-node cosine similarity graph, and detects coordinated outbreaks via $k$-clique corroboration—without ever seeing raw flows, IPs, or local model weights.

---

## 6. Final Goal of Unsupervised Learning, Testing Data, & Live IoT APIs

- **Final Goal**:
  - **Locally**: Unsupervised **benign-only anomaly detection** (trained solely on `BENIGN` flows, no attack labels required!) so each org can detect both known attacks and **zero-day / unseen attacks** (`Scenario D`).
  - **Globally**: Distinguish **true coordinated multi-org attacks** (Scenarios B & D) from **benign drift** (Scenario A) and **coincidental unrelated attacks** (Scenario C) under strict $(\varepsilon, \delta)$-Differential Privacy.
- **How We Test Data**:
  - Real UNB **CICIoT2023** flow records (`data/ciciot2023_sample.csv.gz` — 435,091 stratified flows across `BENIGN` + 33 attack classes), partitioned into 5 non-IID clusters via K-Means (`layer1_data/non_iid_partitioner.py`) with **strictly disjoint** `train`/`val`/`test` pools (`tests/`).
  - Ground-truth labels (`Label`) are **never** used during training; they are used **only at evaluation time** to compute Tier 1 (Local Precision/Recall/F1/FPR) and Tier 2 (Coordinated Recall, Benign Drift FER, Unrelated Collision Rate) metrics.
- **Do We Need an Online API Key for Live IoT Transactions?**
  - **No.** There is no external paid API key. The 5 Org Nodes (`:8001`–`:8005`) run locally as real FastAPI HTTP microservices (`layer7_network/org_node_service.py`) streaming disjoint CICIoT2023 flow epochs and posting real 72-byte DP payloads to the Coordinator (`:8000`). To connect real physical IoT routers/sensors later, you would simply replace the epoch reader in `org_node_service.py` with a live packet/flow feature extractor (e.g. CICFlowMeter / Zeek) feeding the same 39 features.

---

## 7. Proper Summary of the Project (Elevator Pitch)

> **SentinelFL** is a privacy-preserving, federated-style IoT intrusion corroboration system. Instead of forcing 5 independent IoT networks to use the same ML model (`FedAvg`) or share sensitive traffic logs, each organisation runs its own heterogeneous unsupervised detector (`Isolation Forest`, `PCA-SPE`, `Sparse-AE`, or `Masked-AE`) trained only on benign traffic. When anomalies occur, each organisation converts its flagged flows into a model-agnostic 8D behavioural tail profile, adds mathematically calibrated Gaussian Differential Privacy noise, and sends just **72 bytes per epoch** to a Central Coordinator. The Coordinator builds a cosine-similarity graph across organisations and raises a coordinated outbreak alert only when a **$k$-clique** of organisations agrees on the *same* behavioural attack signature—achieving high coordinated-attack and zero-day recall while rejecting benign drift and unrelated local attack collisions.
