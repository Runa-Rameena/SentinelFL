"""Phase 2 verification suite for SentinelFL detectors, profiler, DP, coordinator, and results."""

from __future__ import annotations

import csv
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinelfl.coordinator import (  # noqa: E402
    BASELINE_NAMES,
    CentralCoordinator,
    pairwise_profile_similarity,
)
from sentinelfl.detectors import OrgDetector  # noqa: E402
from sentinelfl.dp import (  # noqa: E402
    BYTES_PER_FLOAT,
    DEFAULT_DELTA,
    PAYLOAD_DIM,
    SENSITIVITY_L2,
    DPMechanism,
    compute_epoch_sum,
    parallel_composition_epsilon,
    rdp_to_dp,
)
from sentinelfl.partitioning import load_sample_dataset, partition_benign_non_iid  # noqa: E402
from sentinelfl.profiler import UnifiedECDFProfiler  # noqa: E402


class TestDetectorsAndProfiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_sample_dataset(ROOT / "data" / "ciciot2023_sample.csv.gz")
        cls.dataset = partition_benign_non_iid(
            df=cls.df,
            seed=42,
            artifact_path=ROOT / "data" / "ciciot2023_partitions.npz",
            use_cache=True,
        )

    def test_if_and_pca_detectors_fit_benign_and_never_suppress(self) -> None:
        for org_id, kind in (("org_1", "if"), ("org_4", "pca")):
            train_df = self.dataset.get_org_split(org_id, "train")
            val_df = self.dataset.get_org_split(org_id, "val")

            det = OrgDetector(kind=kind, target_fpr=0.015, random_state=42, org_id=org_id)
            det.fit(train_df, val_df)

            val_scores = det.score(val_df)
            val_alerts = det.predict_alerts(val_df)
            np.testing.assert_array_equal(val_alerts, det.alerts_from_scores(val_scores))
            np.testing.assert_array_equal(val_alerts, val_scores > det.threshold_)

            val_fpr = float(val_alerts.mean())
            self.assertAlmostEqual(val_fpr, 0.015, delta=0.01)

            q = det.calibrate_scores(val_scores)
            self.assertTrue(np.all((q >= 0.0) & (q <= 1.0)))

    def test_unified_ecdf_profiler_bounds_and_zero_variance_flags(self) -> None:
        # Synthetic zero-variance binary flags + NaN/inf stress test
        rng = np.random.default_rng(7)
        X_ref = rng.normal(size=(128, 39)).astype(np.float32)
        X_ref[:, 17:25] = 0.0  # Constant zero-variance flags
        X_query = rng.normal(scale=3.0, size=(32, 39)).astype(np.float32)
        X_query[:, 17:25] = 0.0
        X_query[0, 3] = np.inf
        X_query[1, 5] = np.nan

        profiler = UnifiedECDFProfiler().fit(X_ref)
        u_syn = profiler.transform(X_query)
        self.assertEqual(u_syn.shape, (32, 8))
        self.assertTrue(np.all(np.isfinite(u_syn)))
        self.assertTrue(np.all(u_syn >= 0.0))
        norms_syn = np.linalg.norm(u_syn, axis=1)
        self.assertTrue(np.all(norms_syn <= 1.0 + 1e-7))

        # Real benign train/val check on org_1
        train_df = self.dataset.get_org_split("org_1", "train")
        val_df = self.dataset.get_org_split("org_1", "val")
        real_prof = UnifiedECDFProfiler().fit(train_df)
        u_real = real_prof.transform(val_df.iloc[:200])
        self.assertEqual(u_real.shape, (200, 8))
        self.assertTrue(np.all(np.isfinite(u_real)))
        self.assertTrue(np.all(u_real >= 0.0))
        self.assertTrue(np.all(np.linalg.norm(u_real, axis=1) <= 1.0 + 1e-7))


class TestDPMechanism(unittest.TestCase):
    def test_sensitivity_zero_alert_release_and_rdp_accounting(self) -> None:
        self.assertAlmostEqual(SENSITIVITY_L2, math.sqrt(2.0), places=12)

        # Reject invalid profiles (negative or L2 > 1)
        alerts = np.array([True, False], dtype=bool)
        bad_neg = np.full((2, 8), -0.1, dtype=np.float64)
        with self.assertRaises(ValueError):
            compute_epoch_sum(alerts, bad_neg)

        bad_norm = np.ones((2, 8), dtype=np.float64)
        with self.assertRaises(ValueError):
            compute_epoch_sum(alerts, bad_norm)

        # Every-epoch release even when m == 0
        zeros = np.zeros(200, dtype=bool)
        profiles = np.zeros((200, 8), dtype=np.float64)
        z_sum = compute_epoch_sum(zeros, profiles)
        np.testing.assert_array_equal(z_sum, np.zeros(PAYLOAD_DIM, dtype=np.float64))

        mech = DPMechanism(epsilon=2.0, delta=DEFAULT_DELTA, seed=42)
        rel = mech.release_epoch(zeros, profiles)
        self.assertEqual(rel.noisy_vector.shape, (PAYLOAD_DIM,))
        self.assertEqual(rel.raw_count, 0)
        self.assertEqual(rel.bytes_sent, PAYLOAD_DIM * BYTES_PER_FLOAT)
        self.assertTrue(np.all(np.isfinite(rel.noisy_vector)))

        # Monotonic sigma vs epsilon and exact RDP->(eps, delta) inversion
        sigmas: list[float] = []
        epsilons = (0.5, 1.0, 2.0, 5.0, 10.0)
        for eps in epsilons:
            m = DPMechanism(epsilon=eps, delta=DEFAULT_DELTA, seed=0)
            sigmas.append(m.sigma)
            achieved, _ = rdp_to_dp(sigma=m.sigma, delta=DEFAULT_DELTA, sensitivity=SENSITIVITY_L2)
            self.assertAlmostEqual(achieved, eps, places=7)

        for prev, nxt in zip(sigmas, sigmas[1:]):
            self.assertGreater(prev, nxt)

        inf_mech = DPMechanism(epsilon=float("inf"), delta=DEFAULT_DELTA, seed=0)
        self.assertEqual(inf_mech.sigma, 0.0)
        self.assertEqual(parallel_composition_epsilon([1.0, 2.0, 0.5]), 2.0)


class TestCentralCoordinator(unittest.TestCase):
    def test_gating_8d_inner_product_and_k_clique_not_star(self) -> None:
        # Pairwise similarity uses only first 8 profile coordinates and max(m_tilde, m_min)
        v1 = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0], dtype=np.float64)
        v2 = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float64)
        sim = pairwise_profile_similarity(v1, v2, m_min=8.0)
        self.assertAlmostEqual(sim, 100.0 / (8.0 * 10.0), places=12)

        # Gating: org_1 has m_tilde=7.9 < m_min=8.0 -> excluded from reporting_orgs
        e1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        e_mid = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64) / math.sqrt(2.0)

        # Star/path topology: org_1 ~ org_2 (sim=0.707) and org_2 ~ org_3 (sim=0.707),
        # but org_1 ~ org_3 (sim=0.0) < threshold=0.5 -> k=3 MUST NOT corroborate!
        star_payloads = {
            "org_1": np.append(10.0 * e1, 10.0),
            "org_2": np.append(10.0 * e_mid, 10.0),
            "org_3": np.append(10.0 * e2, 10.0),
            "org_4": np.append(10.0 * e1, 7.9),  # Below m_min=8.0 gate
            "org_5": np.append(np.zeros(8), 0.0),
        }
        coord_k3 = CentralCoordinator(baseline="dp_profile", k=3, m_min=8.0, threshold=0.50)
        dec_star = coord_k3.evaluate_epoch(star_payloads)
        self.assertEqual(dec_star.reporting_orgs, ("org_1", "org_2", "org_3"))
        self.assertFalse(dec_star.corroborated)
        self.assertEqual(dec_star.corroborated_orgs, ())

        # True 3-clique: org_1, org_2, org_3 all share e1 -> k=3 MUST corroborate
        clique_payloads = {
            "org_1": np.append(10.0 * e1, 10.0),
            "org_2": np.append(10.0 * e1, 10.0),
            "org_3": np.append(10.0 * e1, 10.0),
            "org_4": np.append(np.zeros(8), 0.0),
            "org_5": np.append(np.zeros(8), 0.0),
        }
        dec_clique = coord_k3.evaluate_epoch(clique_payloads)
        self.assertTrue(dec_clique.corroborated)
        self.assertEqual(dec_clique.corroborated_orgs, ("org_1", "org_2", "org_3"))

        # All 5 baselines execute cleanly
        for baseline in BASELINE_NAMES:
            if baseline == "calibrated_score":
                payloads = {
                    f"org_{i}": np.array([9.0, 10.0], dtype=np.float64)
                    for i in range(1, 6)
                }
            else:
                payloads = clique_payloads
            dec = CentralCoordinator(baseline=baseline, k=3, m_min=8.0).evaluate_epoch(payloads)
            if baseline == "local_only":
                self.assertFalse(dec.corroborated)
                self.assertEqual(dec.bytes_received, 0)
            else:
                self.assertTrue(dec.corroborated)


class TestPhase2ResultsArtifacts(unittest.TestCase):
    def test_results_files_exist_and_are_valid(self) -> None:
        summary_path = ROOT / "results" / "experiment_summary.json"
        csv_path = ROOT / "results" / "baseline_comparison.csv"
        self.assertTrue(summary_path.exists(), "results/experiment_summary.json missing")
        self.assertTrue(csv_path.exists(), "results/baseline_comparison.csv missing")

        with summary_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        self.assertIn("config", data)
        self.assertIn("summary", data)
        self.assertTrue(data["config"]["tier1_invariant_across_baselines"])
        self.assertEqual(len(data["config"]["scenarios"]), 4)
        self.assertEqual(len(data["summary"]), 40)

        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 40)

        expected_bytes = {
            "local_only": 0.0,
            "binary": 40.0,
            "calibrated_score": 80.0,
            "profile_nondp": 360.0,
            "dp_profile": 360.0,
        }
        seen_baselines: set[str] = set()
        rate_cols = (
            "local_precision_mean",
            "local_recall_mean",
            "local_f1_mean",
            "local_fpr_mean",
            "coordinated_attack_recall_mean",
            "recall_B_shared_mean",
            "recall_D_holdout_mean",
            "fer_A_benign_drift_mean",
            "collision_rate_C_unrelated_mean",
        )
        for row in rows:
            b = row["baseline"]
            seen_baselines.add(b)
            self.assertEqual(float(row["bytes_per_epoch_mean"]), expected_bytes[b])
            for col in rate_cols:
                val = float(row[col])
                self.assertTrue(math.isfinite(val))
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)

        self.assertEqual(seen_baselines, set(BASELINE_NAMES))


if __name__ == "__main__":
    unittest.main()
