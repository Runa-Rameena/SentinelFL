# SentinelFL — Complete Teammate Onboarding & Technical Reference Guide

> **Audience:** Anirudh (Project Teammate)  
> **Purpose:** Everything you need to understand SentinelFL from first principles ("Explain Like I'm 5") up to research-paper rigor ("Explain Like a Pro"), covering the problem, dataset reality, all 4 pipeline stages, evaluation design, and the live 5-node demo plan.

---

## Table of Contents

1. [Big Picture & Problem Statement](#1-big-picture--problem-statement)
2. [Dataset Reality (`CICIoT2023`)](#2-dataset-reality-ciciot2023)
3. [Stage 1 — Heterogeneous Local Detection](#3-stage-1--heterogeneous-local-detection)
4. [Stage 2 — Unified Post-Detection Behavioural Profiling](#4-stage-2--unified-post-detection-behavioural-profiling)
5. [Stage 3 — Flow-Record-Level Gaussian Differential Privacy](#5-stage-3--flow-record-level-gaussian-differential-privacy)
6. [Stage 4 — Central Coordinator Corroboration](#6-stage-4--central-coordinator-corroboration)
7. [Baselines, Scenarios & Evaluation](#7-baselines-scenarios--evaluation)
8. [Live 5-Node Simulation Demo Plan](#8-live-5-node-simulation-demo-plan)
9. [Modular 7-Layer Codebase & Quick Start](#9-modular-7-layer-codebase--quick-start)
10. [Complete Workflow Component Justifications & Rejected Alternatives](#10-complete-workflow-component-justifications--rejected-alternatives)
11. [Multi-Seed Ablation Results (`results/ablation_summary.json`)](#11-multi-seed-ablation-results-resultsablation_summaryjson)

---

## 1. Big Picture & Problem Statement

### 1.1 What is this?
**SentinelFL** is a privacy-preserving, federated-style collaborative anomaly detection framework across **5 independent IoT Networks / Organisations** (Org A through Org E). Each organisation operates its own fleet of IoT devices behind a local gateway and runs its own **heterogeneous unsupervised anomaly detector** across **4 distinct model families**—specifically, `org_1` and `org_5` run **Isolation Forest (`if`)**, `org_2` runs **PCA Squared Prediction Error (`pca`)**, `org_3` runs **Sparse Autoencoder (`sparse_ae`)**, and `org_4` runs **Masked Autoencoder (`masked_ae`)**. Instead of sharing raw network traffic or averaging neural network weights, each organisation shares **differentially private behavioural evidence** every epoch with a **Central Coordinator**, which checks whether multiple organisations are experiencing the **same** kind of anomaly (corroboration) while never suppressing any organisation's local alerts.

### 1.2 Why does this part exist? (What breaks if we remove it?)
If we remove cross-organisation collaboration and rely on **isolated local detection**, each organisation sees only its own gateway traffic: it cannot distinguish a harmless local traffic quirk (benign drift) from a coordinated, multi-organisation IoT botnet or worm outbreak. Conversely, if organisations simply dump raw flow logs or uncalibrated alerts into a central server:
- **Privacy breaks:** Raw traffic reveals internal device counts, topologies, active services, and user activity.
- **Standard Federated Learning (`FedAvg`) breaks:** `FedAvg` requires all clients to share the *exact same model architecture* so their weight matrices $\theta_i$ can be averaged ($\theta_{\text{global}} = \sum_i \frac{n_i}{n}\theta_i$). You cannot average an Isolation Forest's random split trees with a PCA model's orthogonal eigenvectors!
- **Base Paper Gap (`APEW-Fed`, Qazi et al., *Scientific Reports*, 2026):** Recent 2026 federated IoT IDS work like `APEW-Fed` assumes homogeneous deep/parameterized models across clients whose weights or gradients can be aggregated, and relies on supervised/model-coupled training. It does not solve **cross-organisation corroboration across heterogeneous, unsupervised classical detectors** under formal Differential Privacy without sharing raw data or model parameters.

### 1.3 Explain Like I'm 5
Imagine 5 different hospitals (Org A to Org E). Each hospital has its own security guard who speaks a different language and uses a different checklist to spot suspicious visitors (Guards 1–3 use a "20 Questions" game called Isolation Forest; Guards 4–5 use a "measuring tape" called PCA).
- They aren't allowed to share patient files or security camera videos (privacy!).
- They also can't merge their brains together because their checklists are completely different (why `FedAvg` fails).
- Instead, every 5 minutes, each guard writes a short, slightly fuzzy note on a shared bulletin board saying: *"I saw about 12 weird visitors, and they mostly acted strange in their speed and packet size."*
- The **Central Coordinator** reads the fuzzy notes. If 3 hospitals all say *"weird speed + weird packet size"*, the Coordinator rings the **multi-hospital outbreak bell**. Even if the Coordinator doesn't ring the big bell, each guard still locks their own hospital's doors whenever they spot danger locally.

### 1.4 Explain Like a Pro
- **System Model:** $N = 5$ autonomous IoT network domains $\mathcal{O} = \{1, 2, 3, 4, 5\}$, spanning four heterogeneous detector families: $\mathcal{O}_{\text{IF}} = \{1, 5\}$, $\mathcal{O}_{\text{PCA}} = \{2\}$, $\mathcal{O}_{\text{SparseAE}} = \{3\}$, and $\mathcal{O}_{\text{MaskedAE}} = \{4\}$.
- **Threat Model (Honest-but-Curious):** The Central Coordinator and all peer organisations faithfully execute the protocol (they do not poison updates or drop messages), but any party—or an external observer inspecting the coordinator's transcript—may attempt to infer whether a specific flow record $w$ was present or flagged at organisation $i$ in epoch $t$.
- **Why `FedAvg` is Inapplicable:** Let $\mathcal{M}_i$ be the local detector of organisation $i$. For $i \in \{1,2,3\}$, $\mathcal{M}_i$ is a non-parametric ensemble of binary space-partitioning trees $\{T_b\}_{b=1}^B$; for $i \in \{4,5\}$, $\mathcal{M}_i$ is a linear subspace $V_k \in \mathbb{R}^{d \times k}$. There is no meaningful algebraic homomorphism $\text{Avg}(\{T_b\}, V_k)$, and raw anomaly scores live on incompatible scales.
- **Core Research Question:** Can sharing **DP-protected, unified post-detection behavioural profiles** across heterogeneous unsupervised detectors improve cross-organisation anomaly corroboration (reducing false escalations and cross-attack collisions) compared to sharing binary alerts or scalar calibrated scores?

---

## 2. Dataset Reality (`CICIoT2023`)

### 2.1 What is this?
SentinelFL is evaluated on the official **UNB `CICIoT2023`** dataset (`CIC_IOT_Dataset2023/MERGED_CSV`). The `MERGED_CSV` folder contains **63 CSV files** (`Merged01.csv` through `Merged63.csv`), each containing **39 numeric flow features plus 1 `Label` column** (40 columns total).

### 2.2 Why does this part exist? (What breaks if we remove it?)
Ignoring the physical reality of `CICIoT2023` causes three silent, fatal bugs:
1. **The ~97.65% Attack Skew Trap:** In `CICIoT2023`, benign traffic (`BenignTraffic`) is only **~2.35%** of the dataset, while attacks make up **~97.65%**. If you train an unsupervised detector on a raw merged slice, it treats *attacks* as "normal" and flags benign traffic as anomalous! Even worse, naive accuracy looks like 97.65% for a broken dummy classifier that always predicts "Attack".
2. **Missing Timestamps & Device IDs:** The `MERGED_CSV` schema has **no timestamps** and **no device/IP identifiers**—only the 39 numeric summary features (`Header_Length`, `Protocol Type`, `Time_To_Live`, `Rate`, 7 flag indicators, 4 flag counts, 8 application flags, 7 protocol flags, `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `IAT`, `Number`, `Variance`) and `Label`. Assuming you can group by `device_id` or sort by `timestamp` crashes immediately.
3. **Heavy Tails & Zero-Variance Columns:** Features like `Rate`, `Header_Length`, `IAT`, and `Variance` span many orders of magnitude, while rare protocol flags (e.g., `Telnet`, `IRC`, `ece_flag_number`) can be identically zero in a training split. Without `log1p` scaling and a variance floor, PCA blows up or divides by zero.

### 2.3 Explain Like I'm 5
Imagine you are training a guard dog to recognize burglars, and you hand the dog a photo album where **98 out of 100 photos are burglars** and only **2 are family members**. If the dog learns "whatever I see most is normal," it will bark at your mom and wag its tail at burglars!
So instead:
- We show the dog **only family photos** (`BenignTraffic`) to learn what normal looks like (plus a tiny test with 1–5% sneaky burglar photos to make sure the dog isn't too fragile).
- Since the dataset doesn't have timestamps or nametags, we deal the cards into **5 separate piles** (non-IID organisations) and feed them in synchronized rounds of **200 cards at a time** (epochs).

### 2.4 Explain Like a Pro
- **Verified Schema (`MERGED_CSV`, 63 files, 40 columns):**
  - 39 numeric features: `Header_Length`, `Protocol Type`, `Time_To_Live`, `Rate`, `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `ece_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`, `fin_count`, `rst_count`, `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`, `UDP`, `DHCP`, `ARP`, `ICMP`, `IGMP`, `IPv`, `LLC`, `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `IAT`, `Number`, `Variance`.
  - 1 target column: `Label` (benign vs. 33 attack types across 7 categories).
- **One-Class Training & Contamination Check:**
  - Detectors and benign ECDFs are fitted exclusively on clean `BenignTraffic` ($\text{Label} = \text{BenignTraffic}$).
  - Robustness is audited under **1%–5% benign training contamination** (injecting 1%–5% unlabeled attack flows into the training split) to verify graceful degradation when real-world gateways lack 100% pure baselines.
- **Preprocessing (`log1p` + Variance Floor):**
  - Non-negative heavy-tailed features (skewed counts, rates, sizes, variances) are compressed via $x'_j = \ln(1 + \max(x_j, 0))$ (handling `inf`/`NaN` sanitization first).
  - Standardisation uses a variance floor $\sigma_{\min} > 0$:
    $$\tilde{x}_j = \frac{x'_j - \mu_j}{\max(\sigma_j, \sigma_{\min})}$$
    preventing division by zero on near-constant features such as rare flags (`ece_flag_number`, `Telnet`, `IRC`).
- **Synthetic Non-IID Partitioning & Synchronized Epoch Stream:**
  - Because `MERGED_CSV` lacks `device_id` and `timestamp`, we construct **synthetic non-IID partitions** across the 5 organisations by varying feature-regime / traffic-mix proportions (e.g., different ratios of TCP/UDP/ICMP/HTTP/DNS benign profiles and organisation-specific attack exposures).
  - Evaluation replays flows as a **synchronized epoch stream** of fixed window size $W = 200$ flows per epoch $t$ per organisation $i$.

---

## 3. Stage 1 — Heterogeneous Local Detection

### 3.1 What is this?
Each organisation runs its own local unsupervised anomaly detector on every incoming flow $x \in \mathbb{R}^{39}$ and outputs a binary local alert $a_w \in \{0, 1\}$:
- **Orgs 1 & 5 (`org_1`, `org_5`):** **Isolation Forest (`if`)**.
- **Org 2 (`org_2`):** **PCA Squared Prediction Error (`pca`)**.
- **Org 3 (`org_3`):** **Sparse Autoencoder (`sparse_ae`)**.
- **Org 4 (`org_4`):** **Masked Autoencoder (`masked_ae`)**.
Crucially, **local alerts are never suppressed** by the Central Coordinator.

### 3.2 Why does this part exist? (What breaks if we remove it?)
If all 5 organisations ran the exact same detector, we wouldn't be testing heterogeneous collaboration—real-world organisations independently choose their own security tools. Conversely, if we allowed the Central Coordinator to *override* or *suppress* local alerts when peers disagree, a genuine attack targeting only one organisation (a targeted intrusion) would be silenced by the coordinator, creating a dangerous blind spot.

### 3.3 Explain Like I'm 5
- **Isolation Forest (`org_1`, `org_5`)** is like playing "20 Questions" to find someone in a crowd. If someone is wearing a neon space suit, it only takes **2 questions** (*"Are you glowing?"*) to single them out—short path = weird! If someone looks like everyone else, it takes **15 questions**.
- **PCA-SPE (`org_2`)** is like learning the main dance moves of a normal crowd. If a visitor moves completely off-beat from the normal dance floor, we measure **how far off the stage they fell**—big distance = weird!
- **Sparse Autoencoder (`org_3`)** is like summarizing a visitor using only a tiny checklist of *active* habits (sparsity). Normal visitors are easy to redraw from that short checklist; burglars don't fit the checklist, so the redrawing looks messy.
- **Masked Autoencoder (`org_4`)** is like covering up 25% of a visitor's badge and guessing the hidden numbers from the rest. For normal visitors, the guard guesses right; for burglars whose numbers don't match normal patterns, the guess is way off!
- And why do we never turn off a local alarm? Because if a burglar breaks into **only** House 1, Guard 1 must still call the police locally even if Houses 2–5 are quiet.

### 3.4 Explain Like a Pro
1. **Isolation Forest (Orgs 1–3):**
   - An ensemble of $B$ isolation trees partitions the training benign data via random axis-aligned splits.
   - Let $h(x)$ be the path length (number of edges from root to terminating leaf) for flow $x$, and $E(h(x))$ its average across trees.
   - The expected path length of an unsuccessful search in a Binary Search Tree of $n$ subsampled points is:
     $$c(n) = 2H(n - 1) - \frac{2(n - 1)}{n}, \qquad H(k) = \ln(k) + \gamma \quad (\gamma \approx 0.5772156649)$$
   - The IF anomaly score is:
     $$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}} \in (0, 1]$$
     Scores close to $1$ indicate short path lengths (anomalies); scores $\le 0.5$ indicate normal points. Local alert $a_w = \mathbb{I}[s(x_w, n) \ge \theta_{\text{IF}, i}]$, where $\theta_{\text{IF}, i}$ is calibrated on organisation $i$'s benign validation split (e.g., target local FPR $\alpha_{\text{loc}}$).

2. **PCA-SPE (Orgs 4–5):**
   - Fit PCA on standardized benign training flows $\tilde{X}_{\text{benign}}$, retaining the top-$k$ orthonormal principal eigenvectors $V_k \in \mathbb{R}^{d \times k}$ (e.g., capturing 95% variance).
   - For a standardized test flow $\tilde{x} \in \mathbb{R}^{d}$, the projection onto the normal subspace is $V_k V_k^T \tilde{x}$, and the residual vector lies in the orthogonal anomaly subspace $(I - V_k V_k^T)\tilde{x}$.
   - The **Squared Prediction Error (SPE)** (also known as the $Q$-statistic) is:
     $$\text{SPE}(x) = \|(I - V_k V_k^T)\tilde{x}\|_2^2$$
   - Local alert $a_w = \mathbb{I}[\text{SPE}(x_w) \ge \theta_{\text{PCA}, i}]$, calibrated on benign validation traffic.

3. **Sparse Autoencoder (`org_3`, `sparse_ae`):**
   - A symmetric single-hidden-layer neural autoencoder $f_{\theta}(\tilde{x}) = W_2 \sigma(W_1 \tilde{x} + b_1) + b_2$ with ReLU bottleneck ($d_{\text{hid}} = 16$) trained on benign flows $\tilde{x} \in \mathbb{R}^{39}$ to minimize reconstruction MSE plus an $L_1$ sparsity penalty on hidden activations $h(\tilde{x}) = \text{ReLU}(W_1 \tilde{x} + b_1)$:
     $$\mathcal{L}_{\text{SparseAE}}(\tilde{x}) = \frac{1}{d}\|\tilde{x} - f_{\theta}(\tilde{x})\|_2^2 + \lambda_{\text{L1}} \|h(\tilde{x})\|_1, \qquad \lambda_{\text{L1}} = 10^{-3}$$
   - Anomaly score is the per-flow reconstruction MSE $s_{\text{SAE}}(x) = \frac{1}{d}\|\tilde{x} - f_{\theta}(\tilde{x})\|_2^2$.

4. **Masked Autoencoder (`org_4`, `masked_ae`):**
   - A neural autoencoder ($d_{\text{hid}} = 24$) trained with random feature masking ($p_{\text{mask}} = 0.25$): during each benign training step, a Bernoulli mask $m \sim \text{Bernoulli}(1 - p_{\text{mask}})^d$ zeroes out random coordinates of $\tilde{x}$, and the network learns to reconstruct the **full** unmasked vector $\tilde{x}$ from $m \odot \tilde{x}$:
     $$\mathcal{L}_{\text{MaskedAE}}(\tilde{x}) = \frac{1}{d}\|\tilde{x} - f_{\theta}(m \odot \tilde{x})\|_2^2$$
   - By forcing the bottleneck to infer masked attributes from cross-feature context, Masked-AE captures joint feature dependencies and scores test flows via unmasked reconstruction MSE $s_{\text{MAE}}(x) = \frac{1}{d}\|\tilde{x} - f_{\theta}(\tilde{x})\|_2^2$.

5. **Non-Suppression Invariant:**
   - Local decision: $\hat{y}^{\text{local}}_{i,w} = a_w$.
   - Coordinator decision $\hat{C}_{i,t} \in \{0, 1\}$ is an **escalation / corroboration signal** at the epoch-incident level. Formally, final local action is $\hat{y}^{\text{local}}_{i,w}$ (never gated by $\hat{C}_{i,t}$).

---

## 4. Stage 2 — Unified Post-Detection Behavioural Profiling

### 4.1 What is this?
Whenever organisation $i$'s local detector flags a flow $w$ ($a_w = 1$), Stage 2 translates that raw flow into a **detector-independent, 8-dimensional behavioural profile** $u_w \in [0, 1]^8$ with $\|u_w\|_2 \le 1$. The 8 dimensions correspond to 8 semantic feature groups:
1. **Rate**
2. **Size**
3. **Timing**
4. **Flags**
5. **Flag counts**
6. **Protocol**
7. **Application**
8. **Correlation stats**

### 4.2 Why does this part exist? (What breaks if we remove it?)
- **Why not compare IF scores vs PCA-SPE scores directly?** An IF score of $0.72$ and a PCA-SPE score of $14.3$ live in completely different mathematical spaces. Even after calibration, a scalar score only tells you *"how weird"*—it cannot tell you **in what way** a flow is weird! If Org 1 sees a SYN flood (weird Flags + Rate) and Org 4 sees a DNS amplification attack (weird Application + Size), scalar scores say *"both are 99th-percentile weird"* and falsely merge two unrelated attacks.
- **Why not use PCA-residual vs IF-feature-deviation?** PCA residuals are linear subspace projections, whereas IF feature importance/depth is tree-partition based. They are not directly comparable across detector families.
- **Why Benign-ECDF instead of Z-score or Median/MAD?** Many `CICIoT2023` features are **binary flags or sparse counts** (e.g., `syn_flag_number`, `DNS`, `Telnet`) that equal $0$ for $>95\%$ of benign flows. For those features, $\text{Median} = 0$ and $\text{MAD} = 0$! Dividing $(x - \text{Median}) / \text{MAD}$ produces `0/0` or `inf`. The **Empirical Cumulative Distribution Function (ECDF)** rank handles ties and zero-MAD features cleanly without assuming Gaussianity.

### 4.3 Explain Like I'm 5
Suppose Guard 1 (who plays 20 Questions) and Guard 4 (who uses a measuring tape) both catch a suspicious visitor. Instead of shouting their personal secret scores (*"Score 0.72!"* vs *"Score 14.3!"*), they both fill out the **exact same 8-box report card**:
1. Speed (Rate)
2. Size
3. Timing
4. Flags
5. Flag counts
6. Protocol
7. App type
8. Correlation stats

For every number on the visitor's badge, the guard checks: *"Out of 100 normal visitors, how rare is this?"* (ECDF). If the visitor's speed is rarer than 99% of normal visitors, that box gets a big score. Finally, the guard scales the 8 boxes so they fit inside a standard circle of radius 1 ($\|u_w\|_2 \le 1$). Now Guard 1 and Guard 4 speak the **exact same language**!

### 4.4 Explain Like a Pro
Let $\mathcal{G} = \{g_1, \dots, g_8\}$ be the 8 feature groups partitioning/summarizing the flow features, and let $F_j$ be the **benign ECDF** of feature $j$ fitted on organisation $i$'s local benign training set $\{x^{(b)}_j\}_{b=1}^{M}$:
$$F_j(x) = \frac{1}{M} \sum_{b=1}^{M} \mathbb{I}\left[x^{(b)}_j \le x\right]$$

For a flagged flow $x_w$, we compute:
1. **Two-sided tail $p$-value** for each feature $j$:
   $$p_j(x_w) = 2 \cdot \min\Big(F_j(x_{w,j}),\; 1 - F_j^-(x_{w,j})\Big)$$
   clamped to $[p_{\min}, 1]$ (where $F_j^-(x) = \frac{1}{M}\sum_b \mathbb{I}[x^{(b)}_j < x]$ and $p_{\min} = \frac{1}{M+1}$ prevents $\ln(0)$). Notice that if a binary flag is $0$ for $99\%$ of benign flows and $x_{w,j} = 1$, then $1 - F_j^-(1) = 0.01$, yielding $p_j = 0.02$ cleanly—zero MAD never breaks it.
2. **Negative log-tail surprise:**
   $$t_j = -\ln p_j(x_w) \ge 0$$
3. **Group-level average surprise** for each group $g \in \{1, \dots, 8\}$:
   $$d_g = \frac{1}{|g|} \sum_{j \in g} t_j \ge 0$$
4. **Normalized group share** (with stabilizing constant $\epsilon > 0$):
   $$\pi_g = \frac{d_g}{\sum_{h=1}^{8} d_h + \epsilon} \in [0, 1)$$
5. **Hellinger / Square-root embedding:**
   $$u_g = \sqrt{\pi_g} \ge 0, \qquad u_w = (u_1, \dots, u_8)^T \in [0, 1]^8$$
   Because $\pi_g \ge 0$ and $\sum_{g=1}^8 \pi_g = \frac{\sum_g d_g}{\sum_h d_h + \epsilon} \le 1$, we immediately have:
   $$\|u_w\|_2^2 = \sum_{g=1}^{8} (\sqrt{\pi_g})^2 = \sum_{g=1}^{8} \pi_g \le 1 \implies \|u_w\|_2 \le 1$$

- **Edge Case — Marginal-Correlation Limitation:** Because $p_j$ is computed *marginally* per feature $j$, an attack whose individual features all stay within normal marginal ranges but breaks **joint feature correlations** (e.g., high `Rate` paired with unusually small `Header_Length` where neither alone is extreme) will be invisible to pure marginal tails $t_j$. Including the **Correlation stats** group partially mitigates this, but strictly marginal ECDF profiling remains fundamentally limited on pure-correlation anomalies.

---

## 5. Stage 3 — Flow-Record-Level Gaussian Differential Privacy

### 5.1 What is this?
In every epoch $t$ (of $W = 200$ flows), organisation $i$ sums the behavioural profiles of its locally flagged flows together with a count of flagged flows, and adds calibrated isotropic Gaussian noise **every single epoch** (even when $0$ flows were flagged):
$$\tilde{Z}_{i,t} = \left( \sum_{w \in \text{epoch } t} a_w (u_w, 1) \right) + \mathcal{N}(0, \sigma_{\text{eff}}^2 I_9) = (\tilde{S}_{i,t},\; \tilde{m}_{i,t}) \in \mathbb{R}^8 \times \mathbb{R}$$

### 5.2 Why does this part exist? (What breaks if we remove it?)
1. **Without DP noise:** An honest-but-curious coordinator can reconstruct exact feature-group signatures of flagged flows and detect whether a single specific flow triggered an alert.
2. **Without Every-Epoch Release (including $m_{i,t} = 0$):** If an organisation only sends a message when $m_{i,t} > 0$, then **silence itself leaks information**! An attacker or curious coordinator immediately learns with 100% certainty that $m_{i,t} = 0$ in silent epochs and $m_{i,t} > 0$ in active epochs—completely violating Differential Privacy via a presence/timing side channel.
3. **Why Sum+Count instead of Mean+Binary?** If you release a noisy mean $\bar{u} = \frac{1}{m}\sum u_w$ plus a binary flag $\mathbb{I}[m > 0]$, two things break: (a) when $m=0$, the mean is undefined (`0/0`); (b) when $m=1$, changing or removing 1 record shifts the mean by up to $\sqrt{2}$ *and* flips the binary flag, whereas Sum+Count has a **fixed, constant $L_2$ sensitivity $\Delta_2 = \sqrt{2}$** regardless of $m$.

### 5.3 Explain Like I'm 5
Every 5 minutes, each hospital puts **9 numbers** into an envelope and mails it to the Coordinator—**even if nothing happened** (just mailing `0, 0, ..., 0` plus random static!).
Why mail an envelope when nothing happened? Because if you *only* mailed an envelope during emergencies, anyone watching the mailbox would instantly know *"Aha! Hospital 2 has an emergency right now!"*
Before sealing the envelope, the hospital adds a sprinkle of **calibrated random static** (Gaussian noise) to all 9 numbers. Because every visitor's report card is shrunk to length $\le 1$ (plus $+1$ for the visitor count), changing any single visitor can never nudge the 9-number sum by more than $\sqrt{2} \approx 1.414$. So the random static hides every individual visitor!

### 5.4 Explain Like a Pro
- **Privacy Unit:** **Flow-record-level** DP. Two epoch datasets $D, D'$ are neighbouring ($D \sim D'$) if they differ by **adding/removing** one flow record (add/remove adjacency) or **replacing** one flow record with another (replace-one adjacency).
- **Exact Proof of Tight $L_2$ Sensitivity $\Delta_2 = \sqrt{2}$:**
  Let $f(D) = \sum_{w \in D} a_w (u_w, 1) \in \mathbb{R}^9$, where $a_w \in \{0, 1\}$, $u_w \in [0, 1]^8$, and $\|u_w\|_2 \le 1$.
  - **Case 1 (Add/Remove one flow $w^*$):**
    $$\|f(D) - f(D')\|_2 = \|a_{w^*} (u_{w^*}, 1)\|_2 \le \sqrt{\|u_{w^*}\|_2^2 + 1^2} \le \sqrt{1 + 1} = \sqrt{2}$$
    Equality is achieved when $a_{w^*} = 1$ and $\|u_{w^*}\|_2 = 1$.
  - **Case 2 (Replace-one flow $w \to w'$):**
    - Subcase 2a ($a_w = a_{w'} = 0$): difference is $0$.
    - Subcase 2b (one of $a_w, a_{w'}$ is $1$ and the other is $0$): reduces to Case 1, bound is $\sqrt{2}$.
    - Subcase 2c ($a_w = a_{w'} = 1$): the count coordinate cancels ($1 - 1 = 0$), leaving:
      $$\|f(D) - f(D')\|_2 = \|u_w - u_{w'}\|_2 = \sqrt{\|u_w\|_2^2 + \|u_{w'}\|_2^2 - 2\langle u_w, u_{w'} \rangle}$$
      Crucially, because $u_w, u_{w'} \in [0, 1]^8$ are **non-negative** ($u_w \ge 0, u_{w'} \ge 0$), their inner product is non-negative:
      $$\langle u_w, u_{w'} \rangle = \sum_{g=1}^8 u_{w,g} u_{w',g} \ge 0$$
      Therefore:
      $$\|u_w - u_{w'}\|_2 \le \sqrt{1 + 1 - 0} = \sqrt{2}$$
      Equality is achieved when $u_w = e_1$ and $u_{w'} = e_2$ (orthogonal standard basis vectors).
  Thus, **$\Delta_2 = \sqrt{2}$ is exact and tight** for *both* add/remove and replace-one adjacency!
- **Parallel Composition Across Disjoint Epochs:**
  Because each flow record $w$ belongs to **at most one** epoch $t$ (epochs partition the stream into disjoint subsets $D_t$), releasing $\tilde{Z}_{i,t}$ for $t = 1, 2, \dots, T$ satisfies **parallel composition**: any single flow record's privacy budget is spent only once, not $T$ times.
- **Rényi Differential Privacy (RDP) & $(\varepsilon, \delta)$-DP Conversion:**
  Adding $\mathcal{N}(0, \sigma_{\text{eff}}^2 I_9)$ to a query of $L_2$ sensitivity $\Delta_2 = \sqrt{2}$ satisfies $(\alpha, \varepsilon_{\text{RDP}}(\alpha))$-RDP for all $\alpha > 1$ with:
  $$\varepsilon_{\text{RDP}}(\alpha) = \frac{\alpha \Delta_2^2}{2 \sigma_{\text{eff}}^2} = \frac{\alpha \cdot 2}{2 \sigma_{\text{eff}}^2} = \frac{\alpha}{\sigma_{\text{eff}}^2}$$
  Converting to standard $(\varepsilon, \delta)$-DP via the Mironov (2017) RDP-to-DP bound:
  $$\varepsilon(\delta) = \min_{\alpha > 1} \left( \varepsilon_{\text{RDP}}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right) = \min_{\alpha > 1} \left( \frac{\alpha}{\sigma_{\text{eff}}^2} + \frac{\ln(1/\delta)}{\alpha - 1} \right)$$
  (Note: tighter analytic Gaussian / Balle–Wang conversions can also be used, and both yield exact, auditable $(\varepsilon, \delta)$ guarantees.)

---

## 6. Stage 4 — Central Coordinator Corroboration

### 6.1 What is this?
The Central Coordinator receives $\tilde{Z}_{i,t} = (\tilde{S}_{i,t}, \tilde{m}_{i,t})$ from all 5 organisations at epoch $t$, applies a **free post-processing gate** $\tilde{m}_{i,t} \ge m_{\min}$ to identify "reporting" organisations, computes pairwise **count-normalized inner products** between reporting organisations, and triggers a corroborated incident if there exists a **clique of size $k$** whose pairwise similarities all exceed a benign-calibrated threshold $\tau$.

### 6.2 Why does this part exist? (What breaks if we remove it?)
- **Why a post-processing gate $\tilde{m}_{i,t} \ge m_{\min}$?** If an organisation had $m_{i,t} = 0$ (no attack), its $\tilde{S}_{i,t}$ is pure Gaussian noise! Comparing pure noise vectors creates spurious matches. Gating on $\tilde{m}_{i,t} \ge m_{\min}$ filters out quiet epochs—and because it operates *only* on the already-DP-noised output $\tilde{m}_{i,t}$, it costs **zero** additional privacy budget (DP Post-Processing Theorem). Note: *"reporting"* means **passing this gate**, not *"deciding to send a message"* (every org sends every epoch).
- **Why naive non-negative cosine similarity fails:** Because true profiles $u_w \ge 0$ live in the positive orthant $\mathbb{R}^8_+$, if you clamp noisy vectors $\max(\tilde{S}_i, 0)$ and take cosine similarity, two **completely independent random noise vectors** in $\mathbb{R}^8_+$ still point into the same positive orthant and yield $\mathbb{E}[\cos] \approx 0.64$ (with large spread $\sim 0.5$)! That destroys your ability to tell real agreement from noise.
- **Why $k$-clique instead of a $k$-star?** In a star graph, one noisy hub organisation $A$ might marginally match $B$ and marginally match $C$ even when $B$ and $C$ strongly disagree with each other. Requiring a **$k$-clique** ensures *every pair* among the $k$ organisations agrees on the behavioural signature.

### 6.3 Explain Like I'm 5
Every 5 minutes, the Coordinator opens all 5 envelopes:
1. First, the Coordinator checks the noisy visitor count: *"Does this envelope have at least $m_{\min}$ weird visitors?"* If not, it's probably just static, so ignore it for now.
2. Next, for every pair of noisy hospitals, the Coordinator compares their 8-box report cards—**without** clamping negative static to zero, and dividing by their visitor counts so big hospitals and small hospitals are compared fairly.
3. Finally, the Coordinator looks for a **triangle (or $k$-group) of mutual agreement**: not just *"A agrees with B and A agrees with C"*, but *"A, B, and C ALL agree with each other"* above a threshold $\tau$ learned during peaceful days.

### 6.4 Explain Like a Pro
1. **Free Post-Processing Gate:**
   Let $\mathcal{R}_t = \{i \in \mathcal{O} : \tilde{m}_{i,t} \ge m_{\min}\}$ be the set of reporting organisations at epoch $t$. By the post-processing property of $(\varepsilon, \delta)$-DP, any function of $\{\tilde{Z}_{i,t}\}_{i=1}^5$ preserves the exact same $(\varepsilon, \delta)$ guarantee.
2. **Count-Normalized Inner Product:**
   For any pair $i, j \in \mathcal{R}_t$ ($i \ne j$), define:
   $$\text{Sim}(i, j) = \frac{\langle \tilde{S}_{i,t},\; \tilde{S}_{j,t} \rangle}{\max(\tilde{m}_{i,t},\; m_{\min}) \cdot \max(\tilde{m}_{j,t},\; m_{\min})}$$
   **Why this works mathematically:**
   - Write $\tilde{S}_i = S_i + \eta_i$ where $\eta_i \sim \mathcal{N}(0, \sigma_{\text{eff}}^2 I_8)$ is independent across $i \ne j$.
   - The numerator expectation is $\mathbb{E}[\langle S_i + \eta_i, S_j + \eta_j \rangle] = \langle S_i, S_j \rangle$ (zero noise bias, unlike clamped cosine!).
   - Dividing by $\max(\tilde{m}_i, m_{\min}) \max(\tilde{m}_j, m_{\min})$ normalizes by the estimated count of flagged flows (giving an estimate of $\langle \bar{u}_i, \bar{u}_j \rangle \in [0, 1]$) while $m_{\min}$ prevents denominator explosion when $\tilde{m}_i$ fluctuates near zero.
3. **Benign-Calibrated Threshold $\tau$ & $k$-Clique Rule:**
   - $\tau$ is calibrated on held-out **benign** epochs (e.g., upper quantile of $\text{Sim}(i, j)$ under benign drift) to bound the false corroboration rate.
   - Build an undirected graph $G_t = (\mathcal{R}_t, E_t)$ where $(i, j) \in E_t \iff \text{Sim}(i, j) \ge \tau$.
   - **Corroboration fires** at epoch $t$ iff $G_t$ contains a clique of size $\ge k$ (e.g., $k = 3$ out of $5$ organisations).

---

## 7. Baselines, Scenarios & Evaluation

### 7.1 What is this?
A rigorous two-tier experimental matrix comparing **5 methods** across **4 realistic scenarios** using **Tier 1 (local)** and **Tier 2 (cross-org corroboration)** metrics, governed by a **two-sided falsifiable hypothesis**.

### 7.2 Why does this part exist? (What breaks if we remove it?)
If we only tested "Shared Attack vs. Benign" against "Local-only", a trivial **Binary alert** system (*"did $\ge 3$ orgs fire?"*) would tie SentinelFL! To prove that **8-group behavioural profiling + DP** actually matters, we must test **Concurrent Unrelated Anomalies** (where Binary and Scalar Score fail) and measure **Cross-Attack Collision Rate (CACR)** alongside **False Escalation Rate (FER)**.

### 7.3 Explain Like I'm 5
To prove our fuzzy 8-box report card is genuinely better than simpler ideas, we run a 5-way race across 4 obstacle courses:
- **Course 1 (Benign Drift):** Everyone gets busy with normal holiday shopping traffic—nobody should ring the outbreak bell!
- **Course 2 (Shared Attack):** The same virus hits multiple hospitals—we *should* ring the bell!
- **Course 3 (Concurrent Unrelated Anomalies — the "Trick Question"):** Hospitals 1–3 have a *plumbing leak* and Hospitals 4–5 have a *power outage* at the exact same time. A dumb system that only counts alarms (*"5 alarms! Must be the same emergency!"*) fails this test!
- **Course 4 (Unseen Holdout):** A brand-new mystery virus nobody trained on.

### 7.4 Explain Like a Pro
- **5 Baselines:**
  1. **Local-Only:** No cross-org communication.
  2. **Binary Sharing:** Each org sends a DP/noisy or raw binary alert indicator; coordinator uses $k$-of-$n$ count.
  3. **ECDF-Calibrated Score Sharing (Kriegel et al., 2011):** Each org converts its heterogeneous raw score (IF or SPE) into a unified $[0, 1]$ probability/rank via benign ECDF calibration and shares the scalar score; coordinator uses $k$-of-$n$ score aggregation.
  4. **Non-DP Profile Sharing:** Exact Stage 2 + Stage 4 pipeline with $\sigma_{\text{eff}} = 0$ (privacy-free upper bound).
  5. **DP Profile Sharing (SentinelFL):** Full Stages 1–4 with calibrated Gaussian DP across multiple $(\varepsilon, \delta)$ budgets.
- **4 Evaluation Scenarios:**
  1. **Benign Drift:** Shifted benign traffic distributions across orgs; tests false corroboration resilience.
  2. **Shared Attack:** Same attack family injected into $\ge k$ orgs simultaneously; tests true corroboration recall.
  3. **Concurrent Unrelated Anomalies:** Distinct attack families injected simultaneously into disjoint org subsets (e.g., Attack A on Orgs 1–2, Attack B on Orgs 4–5); tests semantic discrimination.
  4. **Unseen Holdout:** Attack category completely excluded from all threshold/parameter tuning; tests zero-day generalization.
- **Tier 1 vs. Tier 2 Metrics:**
  - **Tier 1 (Local Detection Fidelity):** Local AUROC, F1, FPR per org (invariant across collaborative baselines since local alerts are never suppressed).
  - **Tier 2 (Cross-Org Corroboration Quality):**
    - **False Escalation Rate (FER):** Fraction of benign/non-corroborated epochs where the coordinator falsely triggers a $k$-clique escalation.
    - **Alert-Level Amplification:** Ratio/change in escalated alert volume relative to isolated local alerts.
    - **Cross-Attack Collision Rate (CACR):** In the *Concurrent Unrelated Anomalies* scenario, the fraction of epochs where unrelated attacks across orgs are falsely linked into a single corroborated clique.
- **Two-Sided Falsifiable Hypothesis:**
  - *Confirmed if:* DP Profile Sharing achieves significantly lower **CACR** and **FER** than Binary and ECDF-Calibrated Score baselines while maintaining high corroboration recall on **Shared Attack** and **Unseen Holdout** at practical $(\varepsilon, \delta)$ budgets.
  - *Falsified if:* DP noise at target $\varepsilon$ degrades similarity separability such that DP Profile Sharing fails to outperform ECDF-Calibrated Score on CACR/FER, or collapses Shared Attack recall.

---

## 8. Live 5-Node Simulation Demo Plan

### 8.1 What is this?
A live, single-laptop demonstration executing **5 independent IoT network node processes** (Orgs 1–3 running Isolation Forest, Orgs 4–5 running PCA-SPE) communicating over local IPC/HTTP/sockets with **1 Central Coordinator** process and a live visualization dashboard.

### 8.2 Why does this part exist? (What breaks if we remove it?)
Static plots in slides don't prove that the system runs end-to-end under real-time epoch synchronization ($W = 200$ flows), heterogeneous detectors, and every-epoch DP noise injection. Running 5 separate node workers + 1 Coordinator live on one laptop proves architectural decoupling: the Coordinator genuinely never sees raw CSV rows or local model objects.

### 8.3 Explain Like I'm 5
Instead of just showing drawings of the 5 hospitals, we open **6 little programs** on one laptop: 5 "Hospital" programs and 1 "Coordinator" program. As we feed traffic cards in real time, you can watch the 5 Hospitals raise their local flags, sprinkle static into their 9-number envelopes, and mail them to the Coordinator—and watch the Coordinator light up a green or red triangle on screen!

### 8.4 Explain Like a Pro
- **Process Topology (Single Laptop):**
  - **5 Node Workers (`org_1`/`org_5` = `if`; `org_2` = `pca`; `org_3` = `sparse_ae`; `org_4` = `masked_ae`):** Each loads only its own non-IID `CICIoT2023` partition, fits its local detector + benign ECDF on its own `BenignTraffic` split, and streams synchronized epochs ($W = 200$ flows/epoch).
  - **Every-Epoch DP Payload:** Each node transmits only $\tilde{Z}_{i,t} = (\tilde{S}_{i,t}, \tilde{m}_{i,t}) \in \mathbb{R}^9$ to the Coordinator (even when $m_{i,t} = 0$).
  - **1 Central Coordinator:** Applies the free post-processing gate $\tilde{m}_{i,t} \ge m_{\min}$, computes the $5 \times 5$ count-normalized inner product matrix $\text{Sim}(i, j)$, checks for a $k$-clique above $\tau$, and logs Tier 1 + Tier 2 metrics live.
  - **Live Dashboard:** Displays per-org local alert timelines (showing non-suppression), live $(\varepsilon, \delta)$ privacy budget accounting, the pairwise similarity heatmap, and $k$-clique corroboration events across all 4 demo scenarios (Benign Drift, Shared Attack, Concurrent Unrelated Anomalies, Unseen Holdout).

---

## 9. Modular 7-Layer Codebase & Quick Start

Each sub-layer is implemented as a single-responsibility `.py` module under `src/sentinelfl/`, with backward-compatible top-level facades (`features.py`, `partitioning.py`, `detectors.py`, `profiler.py`, `dp.py`, `coordinator.py`, `evaluate.py`, `nodes.py`):

```text
src/sentinelfl/
├── layer1_data/
│   ├── schema.py              # 39 CICIoT2023 features, LOG1P_FEATURES, 8-group FEATURE_GROUPS
│   ├── preprocessing.py       # Non-finite sanitization, log1p, std_floor FeaturePreprocessor
│   ├── non_iid_partitioner.py # 5-org non-IID benign splits + 8-class HOLDOUT isolation
│   └── epoch_stream.py        # Disjoint W=200 epoch stream across Scenarios A/B/C/D
├── layer2_detectors/
│   ├── base_detector.py       # BaseOrgDetector, OrgDetector factory, ECDF score calibration
│   ├── isolation_forest.py    # IsolationForestDetector (org_1, org_5)
│   ├── pca_spe.py             # PCASPEDetector (org_2)
│   ├── sparse_ae.py           # SparseAutoencoderDetector — PyTorch CPU MSE + L1 (org_3)
│   └── masked_ae.py           # MaskedAutoencoderDetector — PyTorch CPU feature masking (org_4)
├── layer3_profiling/
│   └── ecdf_tail_profiler.py  # UnifiedECDFProfiler -> 8D unit-ball profile u_w (||u_w||_2 <= 1)
├── layer4_privacy/
│   └── gaussian_dp.py         # DPMechanism (Delta_2=sqrt(2), RDP-to-DP accounting, 9D release)
├── layer5_corroboration/
│   ├── similarity.py          # m_min gating, unbiased count-normalized inner product, tau_sim
│   ├── clique_detector.py     # Exact k-clique corroboration graph solver
│   └── baselines.py           # CentralCoordinator (local_only, binary, calibrated_score, profile_nondp, dp_profile)
├── layer6_evaluation/
│   ├── metrics.py             # Tier-1 local & Tier-2 coordination metrics
│   └── ablations.py           # 4 multi-seed ablations (heterogeneity, epsilon, k/tau_sim, contamination)
└── layer7_network/
    ├── org_node_service.py    # FastAPI org node (:8001..:8005) — raw traffic stays local
    └── coordinator_service.py # FastAPI Central Coordinator (:8000) + live dashboard UI
```

### Quick Commands
```powershell
# 1. Run all unit tests
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Run 5-baseline experiments & 4 panel ablations
python scripts/run_experiments.py
python scripts/run_ablations.py

# 3. Launch the 6-node live HTTP network (:8000 coordinator, :8001..:8005 org nodes)
python run_network.py
```

---

## 10. Complete Workflow Component Justifications & Rejected Alternatives

### 10.1 Layer-by-Layer Sub-Layer Justification

| Layer / File | Why It Exists & What Breaks Without It |
| :--- | :--- |
| **`layer1_data/schema.py`** | Enforces a mutually-exclusive, collectively-exhaustive 8-group partition of all 39 `CICIoT2023` features (`validate_feature_groups()`). Without it, profiling can silently drop features or double-count correlated flags. |
| **`layer1_data/preprocessing.py`** | Sanitizes non-finite values (`1,000` rows in full `CICIoT2023`, including `991` `+inf` in `Rate`), compresses 15 heavy-tailed features via `log1p`, and standardizes with `std_floor=1e-6` fitted strictly on `train`. Without it, sparse zero-variance flags (`Telnet`, `IRC`, `ece_flag_number`) cause division-by-zero in PCA/AEs, and fitting on `val`/`test` leaks test statistics. |
| **`layer1_data/non_iid_partitioner.py`** | Isolates clean `BenignTraffic` (~2.35% of `CICIoT2023`), builds 5 non-IID org splits via feature-regime clustering, and holds out 8 unseen attack classes. Without it, random splitting yields IID nodes and ~97.65% attack skew poisons unsupervised training. |
| **`layer1_data/epoch_stream.py`** | Emits synchronized disjoint epochs ($W=200$) across Scenarios A–D. Disjointness is mandatory for DP **parallel composition** (a flow is spent once, not $T$ times). |
| **`layer2_detectors/base_detector.py`** | Enforces benign-only `fit`, quantile threshold $\tau_i$ at `target_fpr=0.015`, ECDF score calibration, and the **non-suppression invariant**. |
| **`layer2_detectors/{isolation_forest,pca_spe,sparse_ae,masked_ae}.py`** | Provides 4 genuinely heterogeneous unsupervised paradigms (tree ensembles, linear subspace projection, L1-sparse neural bottleneck, and masked cross-feature reconstruction). |
| **`layer3_profiling/ecdf_tail_profiler.py`** | Maps flagged flows from *any* detector into a unified 8D unit-ball profile $u_w \in \mathbb{R}^8_{\ge 0}$ ($\lVert u_w \rVert_2 \le 1$), enabling cross-family semantic comparison and bounding L2 norm for DP. |
| **`layer4_privacy/gaussian_dp.py`** | Sums $a_w(u_w, 1) \in \mathbb{R}^9$ with tight sensitivity $\Delta_2 = \sqrt{2}$, adds $\mathcal{N}(0, \sigma^2 I_9)$ via Mironov (2017) RDP-to-DP ($\delta=10^{-5}$), and releases every epoch (`360 B/epoch`) to prevent silence side channels. |
| **`layer5_corroboration/similarity.py`** | Applies free post-processing gate $\tilde{m}_{i,t} \ge m_{\min}$ ($m_{\min}=8.0$) and unbiased count-normalized inner product without clamping $\tilde{S}$. |
| **`layer5_corroboration/clique_detector.py`** | Solves exact $k$-clique mutual agreement so concurrent unrelated attacks or noisy bridge nodes cannot merge into false global alerts. |
| **`layer5_corroboration/baselines.py`** | Evaluates all 5 baselines (`local_only`, `binary`, `calibrated_score`, `profile_nondp`, `dp_profile`) on identical Tier-1 inputs. |
| **`layer6_evaluation/{metrics,ablations}.py`** | Separates Tier-1 local fidelity from Tier-2 coordination quality and runs the 4 multi-seed panel ablations. |
| **`layer7_network/{org_node,coordinator}_service.py`** | Enforces physical process/HTTP isolation of raw flows (`:8001..:8005` $\to$ `:8000`) with a live SOC dashboard. |

### 10.2 Why Alternative Approaches Are Rejected

| Rejected Alternative | Why It Fails in SentinelFL |
| :--- | :--- |
| **Standard `FedAvg`** | Averages homogeneous weight tensors ($\theta_{\text{global}} = \sum_i \frac{n_i}{n}\theta_i$); there is no algebraic way to average IF split trees, PCA eigenvectors, Sparse-AE weights, and Masked-AE weights. |
| **Raw Data / Feature Sharing** | Exposes internal device counts, active protocols/services, and traffic volumes to the coordinator and peers. |
| **Median / MAD Normalization** | Sparse binary/protocol flags in `CICIoT2023` equal `0` for $>95\%$ of benign flows, yielding $\text{Median} = 0$ and $\text{MAD} = 0$ (`0/0` or `inf`). Rank-based ECDF handles ties cleanly. |
| **Naive Cosine Similarity** | Dividing by $\lVert \tilde{S}_i \rVert_2 \lVert \tilde{S}_j \rVert_2$ explodes or flips sign when $\tilde{S}_i$ is dominated by zero-mean DP noise on benign/low-alert epochs. |
| **Star / Majority Voting** | Ignores behavioural semantics, causing high benign-drift FER (`binary` FER = `0.45` at $\varepsilon=0.5, k=2$) and failing to separate concurrent unrelated attacks. |

---

## 11. Multi-Seed Ablation Results (`results/ablation_summary.json`)

All 4 ablations were executed across **5 random seeds (`42..46`)**, $W = 200$ flows/epoch, `4` epochs/scenario, `target_fpr = 0.015`, `m_min = 8.0`, $\delta = 10^{-5}$. Default config: `full_4model` (`if`, `pca`, `sparse_ae`, `masked_ae`, `if`), $\varepsilon = 2.0$, $k = 3$.

### 11.1 Detector Heterogeneity ($\varepsilon = 2.0, k = 3$)

| Variant | Local Prec | Local Recall | Local F1 | Local FPR | Coord Recall | Recall B (Shared) | Recall D (Holdout) | FER A (Drift) | Collision C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical_2model` (IF + PCA) | 0.9140 | 0.7975 | 0.8518 | 0.0174 | 0.200 | 0.250 | 0.150 | 0.000 | 0.400 |
| `neural_ae_2model` (Sparse-AE + Masked-AE) | 0.9318 | 0.8405 | 0.8838 | 0.0143 | 0.425 | 0.450 | 0.400 | 0.000 | 0.550 |
| `full_4model` (IF + PCA + Sparse-AE + Masked-AE) | 0.9264 | 0.7988 | 0.8579 | 0.0147 | 0.300 | 0.350 | 0.250 | 0.000 | 0.450 |

### 11.2 Privacy Budget $\varepsilon$ Sweep (`full_4model`, $k = 3$)

| $\varepsilon$ | Local F1 | Coord Recall | Recall B (Shared) | Recall D (Holdout) | FER A (Drift) | Collision C | Alert Amp | Bytes/Epoch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5` | 0.8579 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 360.0 |
| `1.0` | 0.8579 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 360.0 |
| `2.0` | 0.8579 | 0.300 | 0.350 | 0.250 | 0.000 | 0.450 | 0.0058 | 360.0 |
| `5.0` | 0.8579 | 0.925 | 1.000 | 0.850 | 0.000 | 1.000 | 0.0157 | 360.0 |
| `10.0` | 0.8579 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.0167 | 360.0 |
| `inf` (non-DP) | 0.8579 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.0168 | 360.0 |

### 11.3 Clique Size $k$ & Similarity Threshold $\tau_{\text{sim}}$ Sweep (`full_4model`, $\varepsilon = 2.0$)

| $k$ | $\tau_{\text{sim}}$ | Coord Recall | Recall B (Shared) | Recall D (Holdout) | FER A (Drift) | Collision C | Alert Amp |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `0.35` | 1.000 | 1.000 | 1.000 | 0.150 | 1.000 | 0.0175 |
| `2` | `0.65` | 1.000 | 1.000 | 1.000 | 0.050 | 1.000 | 0.0170 |
| `2` | `0.80` | 0.975 | 1.000 | 0.950 | 0.050 | 1.000 | 0.0162 |
| `2` | `0.90` | 0.875 | 0.950 | 0.800 | 0.050 | 1.000 | 0.0139 |
| `2` | `0.95` | 0.725 | 0.800 | 0.650 | 0.050 | 0.950 | 0.0114 |
| `3` | `0.35` | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.0170 |
| `3` | `0.65` | 0.925 | 1.000 | 0.850 | 0.000 | 1.000 | 0.0160 |
| `3` | `0.80` | 0.700 | 1.000 | 0.400 | 0.000 | 0.950 | 0.0132 |
| `3` | `0.90` | 0.350 | 0.450 | 0.250 | 0.000 | 0.650 | 0.0074 |
| `3` | `0.95` | 0.175 | 0.250 | 0.100 | 0.000 | 0.350 | 0.0039 |

### 11.4 Training Contamination Robustness (`full_4model`, $\varepsilon = 2.0, k = 3$)

| Contamination Rate | Local Prec | Local Recall | Local F1 | Local FPR | Coord Recall | Recall B (Shared) | Recall D (Holdout) | FER A (Drift) | Collision C |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0%` (clean) | 0.9264 | 0.7988 | 0.8579 | 0.0147 | 0.300 | 0.350 | 0.250 | 0.000 | 0.450 |
| `2%` | 0.9130 | 0.7850 | 0.8442 | 0.0173 | 0.475 | 0.600 | 0.350 | 0.000 | 0.600 |
| `5%` | 0.9111 | 0.7059 | 0.7955 | 0.0160 | 0.425 | 0.500 | 0.350 | 0.050 | 0.550 |

