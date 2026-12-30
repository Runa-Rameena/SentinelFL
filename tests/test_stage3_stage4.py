"""Unit tests for Stage 3 (dp.py) and Stage 4 (coordinator.py)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from sentinelfl.coordinator import (
    BASELINE_NAMES,
    CentralCoordinator,
    pairwise_profile_similarity,
)
from sentinelfl.dp import (
    DEFAULT_DELTA,
    SENSITIVITY_L2,
    SUPPORTED_EPSILONS,
    DPMechanism,
    calibrate_gaussian_sigma,
    compute_epoch_sum,
    parallel_composition_epsilon,
    rdp_epsilon,
    rdp_to_dp,
)


class TestStage3DP(unittest.TestCase):
    def test_sensitivity_is_sqrt_2(self) -> None:
        self.assertAlmostEqual(SENSITIVITY_L2, math.sqrt(2.0), places=12)

    def test_rdp_calibration_roundtrip_all_epsilons(self) -> None:
        for eps in SUPPORTED_EPSILONS:
            sigma = calibrate_gaussian_sigma(epsilon=eps, delta=DEFAULT_DELTA)
            if math.isinf(eps):
                self.assertEqual(sigma, 0.0)
                achieved, _ = rdp_to_dp(sigma=sigma, delta=DEFAULT_DELTA)
                self.assertTrue(math.isinf(achieved))
            else:
                self.assertGreater(sigma, 0.0)
                achieved, opt_alpha = rdp_to_dp(sigma=sigma, delta=DEFAULT_DELTA)
                self.assertGreater(opt_alpha, 1.0)
                self.assertAlmostEqual(achieved, eps, places=9)
                # Verify optimality: nearby alphas give >= achieved epsilon
                for delta_a in (-0.1, 0.1):
                    alt_alpha = max(1.01, opt_alpha + delta_a)
                    alt_eps = rdp_epsilon(alt_alpha, sigma) + math.log(1.0 / DEFAULT_DELTA) / (
                        alt_alpha - 1.0
                    )
                    self.assertGreaterEqual(alt_eps + 1e-12, achieved)

    def test_parallel_composition(self) -> None:
        self.assertAlmostEqual(parallel_composition_epsilon([2.0, 2.0, 2.0, 2.0]), 2.0)

    def test_epoch_sum_and_every_epoch_release_when_zero(self) -> None:
        W = 200
        alerts = np.zeros(W, dtype=bool)
        profiles = np.zeros((W, 8), dtype=np.float64)

        raw = compute_epoch_sum(alerts, profiles)
        self.assertEqual(raw.shape, (9,))
        np.testing.assert_array_equal(raw, np.zeros(9))

        mech = DPMechanism(epsilon=2.0, delta=DEFAULT_DELTA, seed=123)
        rel = mech.release_epoch(alerts, profiles)
        self.assertEqual(rel.raw_count, 0)
        self.assertEqual(rel.noisy_vector.shape, (9,))
        self.assertEqual(rel.noisy_profile_sum.shape, (8,))
        self.assertFalse(np.allclose(rel.noisy_vector, 0.0))

        mech_inf = DPMechanism(epsilon=float("inf"), delta=DEFAULT_DELTA, seed=123)
        rel_inf = mech_inf.release_epoch(alerts, profiles)
        np.testing.assert_array_equal(rel_inf.noisy_vector, np.zeros(9))

    def test_profile_validation_enforces_dp_sensitivity_assumptions(self) -> None:
        alerts = np.array([True, False])
        bad_neg = np.array([[-0.1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=float)
        with self.assertRaises(ValueError):
            compute_epoch_sum(alerts, bad_neg)

        bad_norm = np.array([[1.0, 1.0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=float)
        with self.assertRaises(ValueError):
            compute_epoch_sum(alerts, bad_norm)

    def test_score_and_binary_releases(self) -> None:
        alerts = np.array([True, True, False, True])
        scores = np.array([0.9, 0.8, 0.1, 0.7])
        mech_score = DPMechanism(epsilon=5.0, seed=7)
        rel_s = mech_score.release_score_epoch(alerts, scores)
        self.assertEqual(rel_s.noisy_vector.shape, (2,))
        self.assertEqual(rel_s.raw_count, 3)

        mech_bin = DPMechanism(epsilon=5.0, sensitivity=1.0, seed=7)
        rel_b = mech_bin.release_binary_epoch(alerts)
        self.assertEqual(rel_b.noisy_vector.shape, (1,))
        self.assertEqual(rel_b.raw_count, 3)


class TestStage4Coordinator(unittest.TestCase):
    def test_all_five_baselines_supported(self) -> None:
        for b in BASELINE_NAMES:
            coord = CentralCoordinator(baseline=b, k=3, m_min=8.0)
            self.assertEqual(coord.baseline, b)

    def test_local_only_never_corroborates(self) -> None:
        coord = CentralCoordinator(baseline="local_only", k=2, m_min=5.0)
        payloads = {f"org_{i}": np.ones(9) * 50.0 for i in range(1, 6)}
        dec = coord.evaluate_epoch(payloads)
        self.assertFalse(dec.corroborated)
        self.assertEqual(dec.corroborated_orgs, ())
        self.assertEqual(dec.bytes_received, 0)

    def test_binary_gate_and_k_of_n(self) -> None:
        coord = CentralCoordinator(baseline="binary", k=3, m_min=10.0)
        payloads_2 = {
            "org_1": np.array([12.0]),
            "org_2": np.array([15.0]),
            "org_3": np.array([9.5]),
            "org_4": np.array([2.0]),
            "org_5": np.array([0.0]),
        }
        dec2 = coord.evaluate_epoch(payloads_2)
        self.assertFalse(dec2.corroborated)
        self.assertEqual(dec2.reporting_orgs, ("org_1", "org_2"))

        payloads_3 = dict(payloads_2, org_3=np.array([10.0]))
        dec3 = coord.evaluate_epoch(payloads_3)
        self.assertTrue(dec3.corroborated)
        self.assertEqual(dec3.corroborated_orgs, ("org_1", "org_2", "org_3"))

    def test_calibrated_score_gate_and_threshold(self) -> None:
        coord = CentralCoordinator(baseline="calibrated_score", k=2, m_min=10.0, threshold=0.8)
        payloads = {
            "org_1": np.array([18.0, 20.0]),  # q_bar = 0.90 >= 0.8
            "org_2": np.array([17.0, 20.0]),  # q_bar = 0.85 >= 0.8
            "org_3": np.array([10.0, 20.0]),  # q_bar = 0.50 < 0.8
            "org_4": np.array([9.0, 9.0]),    # gated out (< m_min)
            "org_5": np.array([1.0, 2.0]),    # gated out
        }
        dec = coord.evaluate_epoch(payloads)
        self.assertTrue(dec.corroborated)
        self.assertEqual(dec.reporting_orgs, ("org_1", "org_2", "org_3"))
        self.assertEqual(dec.corroborated_orgs, ("org_1", "org_2"))

    def test_pairwise_similarity_no_clamping_and_star_vs_clique(self) -> None:
        # Negative coordinates in noisy sum should not be clamped
        v1 = np.array([-2.0, 10.0, 0, 0, 0, 0, 0, 0, 10.0])
        v2 = np.array([2.0, 10.0, 0, 0, 0, 0, 0, 0, 10.0])
        sim = pairwise_profile_similarity(v1, v2, m_min=8.0)
        self.assertAlmostEqual(sim, (100.0 - 4.0) / 100.0)

        # Star graph (1-2 and 1-3 agree, but 2-3 disagree) MUST NOT trigger 3-clique
        u_1 = np.array([1 / math.sqrt(2), 1 / math.sqrt(2), 0, 0, 0, 0, 0, 0])
        u_2 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
        u_3 = np.array([0, 1.0, 0, 0, 0, 0, 0, 0])
        star_payloads = {
            "org_1": np.concatenate([20.0 * u_1, [20.0]]),
            "org_2": np.concatenate([20.0 * u_2, [20.0]]),
            "org_3": np.concatenate([20.0 * u_3, [20.0]]),
            "org_4": np.zeros(9),
            "org_5": np.zeros(9),
        }
        # sim(1,2) = 1/sqrt(2) ~= 0.707, sim(1,3) ~= 0.707, sim(2,3) = 0.0
        coord_k3 = CentralCoordinator(baseline="dp_profile", k=3, m_min=8.0, threshold=0.5)
        dec_k3 = coord_k3.evaluate_epoch(star_payloads)
        self.assertFalse(dec_k3.corroborated)

        # With k=2, edges (1,2) and (1,3) DO form 2-cliques
        coord_k2 = CentralCoordinator(baseline="dp_profile", k=2, m_min=8.0, threshold=0.5)
        dec_k2 = coord_k2.evaluate_epoch(star_payloads)
        self.assertTrue(dec_k2.corroborated)
        self.assertEqual(dec_k2.corroborated_orgs, ("org_1", "org_2", "org_3"))

    def test_benign_calibration_under_noise_and_gate(self) -> None:
        raw_benign = [
            {f"org_{i}": np.array([0.2, 0.1, 0, 0, 0, 0, 0, 0, 2.0]) for i in range(1, 6)}
            for _ in range(4)
        ]
        mech = DPMechanism(epsilon=0.5, seed=99)
        coord = CentralCoordinator(baseline="dp_profile", k=3, m_min=8.0)
        tau = coord.calibrate_from_raw_benign(raw_benign, dp_mechanism=mech, n_repeats=30, seed=42)
        self.assertIsNotNone(tau)
        self.assertTrue(np.isfinite(tau))


if __name__ == "__main__":
    unittest.main()
