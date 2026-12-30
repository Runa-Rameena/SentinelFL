"""Verification suite for the 7-layer modular architecture, AE detectors, ablations, and docs."""

from __future__ import annotations

import csv
import importlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinelfl import coordinator, detectors, dp, evaluate, features, nodes, partitioning, profiler  # noqa: E402
from sentinelfl.layer1_data import load_sample_dataset, partition_benign_non_iid  # noqa: E402
from sentinelfl.layer2_detectors import (  # noqa: E402
    IsolationForestDetector,
    MaskedAutoencoderDetector,
    PCASPEDetector,
    SparseAutoencoderDetector,
    create_detector,
)
from sentinelfl.layer7_network import ORG_DETECTOR_MAP, get_org_detector_map  # noqa: E402


class TestLayerArchitectureAndFacades(unittest.TestCase):
    def test_all_7_layer_subpackages_and_single_responsibility_files(self) -> None:
        expected_files = {
            "layer1_data": ("__init__.py", "schema.py", "preprocessing.py", "non_iid_partitioner.py", "epoch_stream.py"),
            "layer2_detectors": ("__init__.py", "base_detector.py", "isolation_forest.py", "pca_spe.py", "sparse_ae.py", "masked_ae.py"),
            "layer3_profiling": ("__init__.py", "ecdf_tail_profiler.py"),
            "layer4_privacy": ("__init__.py", "gaussian_dp.py"),
            "layer5_corroboration": ("__init__.py", "similarity.py", "clique_detector.py", "baselines.py"),
            "layer6_evaluation": ("__init__.py", "metrics.py", "ablations.py"),
            "layer7_network": ("__init__.py", "org_node_service.py", "coordinator_service.py"),
        }
        pkg_root = SRC / "sentinelfl"
        for pkg, files in expected_files.items():
            pkg_dir = pkg_root / pkg
            self.assertTrue(pkg_dir.is_dir(), f"Missing layer package {pkg}")
            for fname in files:
                fpath = pkg_dir / fname
                self.assertTrue(fpath.is_file(), f"Missing {pkg}/{fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty {pkg}/{fname}")
            mod = importlib.import_module(f"sentinelfl.{pkg}")
            self.assertIsNotNone(mod)

    def test_top_level_facades_backward_compatible(self) -> None:
        self.assertTrue(hasattr(features, "RAW_FEATURE_NAMES"))
        self.assertTrue(hasattr(features, "FeaturePreprocessor"))
        self.assertTrue(hasattr(partitioning, "partition_benign_non_iid"))
        self.assertTrue(hasattr(partitioning, "build_epoch_stream"))
        self.assertTrue(hasattr(detectors, "OrgDetector"))
        self.assertTrue(hasattr(detectors, "create_detector"))
        self.assertTrue(hasattr(profiler, "UnifiedECDFProfiler"))
        self.assertTrue(hasattr(dp, "DPMechanism"))
        self.assertTrue(hasattr(coordinator, "CentralCoordinator"))
        self.assertTrue(hasattr(evaluate, "run_benchmark_suite"))
        self.assertTrue(hasattr(evaluate, "run_all_ablations"))
        self.assertTrue(hasattr(nodes, "create_org_app"))
        self.assertTrue(hasattr(nodes, "create_coordinator_app"))


class TestAutoencoderDetectorsAndNetworkSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_sample_dataset(ROOT / "data" / "ciciot2023_sample.csv.gz")
        cls.dataset = partition_benign_non_iid(
            df=cls.df,
            seed=42,
            artifact_path=ROOT / "data" / "ciciot2023_partitions.npz",
            use_cache=True,
        )

    def test_sparse_ae_and_masked_ae_fit_calibrate_and_alert(self) -> None:
        train_df = self.dataset.get_org_split("org_3", "train").iloc[:2000]
        val_df = self.dataset.get_org_split("org_3", "val").iloc[:500]
        atk_df = self.df[self.df["Label"] == "DDOS-ICMP_FLOOD"].iloc[:100]

        for kind, cls_type in (
            ("sparse_ae", SparseAutoencoderDetector),
            ("masked_ae", MaskedAutoencoderDetector),
        ):
            det = create_detector(kind, target_fpr=0.015, epochs=5, random_state=42, org_id="org_3")
            self.assertIsInstance(det, cls_type)
            det.fit(train_df, val_df)

            val_scores = det.score(val_df)
            atk_scores = det.score(atk_df)
            self.assertTrue(np.all(np.isfinite(val_scores)))
            self.assertTrue(np.all(np.isfinite(atk_scores)))

            val_q = det.calibrate_scores(val_scores)
            self.assertTrue(np.all((val_q >= 0.0) & (val_q <= 1.0)))

            val_alerts = det.predict_alerts(val_df)
            np.testing.assert_array_equal(val_alerts, det.alerts_from_scores(val_scores))
            np.testing.assert_array_equal(val_alerts, val_scores > det.threshold_)
            self.assertGreater(float(det.predict_alerts(atk_df).mean()), 0.5)

    def test_network_layer_supports_all_4_detector_types(self) -> None:
        self.assertEqual(set(ORG_DETECTOR_MAP.values()), {"if", "pca", "sparse_ae", "masked_ae"})
        resolved = get_org_detector_map()
        self.assertEqual(len(resolved), 5)
        for kind, expected_cls in (
            ("if", IsolationForestDetector),
            ("pca", PCASPEDetector),
            ("sparse_ae", SparseAutoencoderDetector),
            ("masked_ae", MaskedAutoencoderDetector),
        ):
            self.assertIsInstance(create_detector(kind), expected_cls)
            self.assertEqual(detectors.OrgDetector(kind=kind).kind, kind)


class TestAblationAndDocumentationArtifacts(unittest.TestCase):
    def test_ablation_outputs_and_docs_exist_and_valid(self) -> None:
        ablation_json = ROOT / "results" / "ablation_summary.json"
        ablation_csv = ROOT / "results" / "ablation_comparison.csv"
        guide_md = ROOT / "SentinelFL_Teammate_Guide.md"
        guide_pdf = ROOT / "SentinelFL_Teammate_Guide.pdf"

        for p in (ablation_json, ablation_csv, guide_md, guide_pdf):
            self.assertTrue(p.is_file(), f"Missing artifact: {p}")
            self.assertGreater(p.stat().st_size, 100, f"Artifact unexpectedly small: {p}")

        self.assertFalse((ROOT / "docs" / "WORKFLOW_JUSTIFICATION.md").exists())
        self.assertFalse((ROOT / "README.md").exists())
        guide_text = guide_md.read_text(encoding="utf-8")
        self.assertIn("layer1_data", guide_text)
        self.assertIn("Sparse-AE", guide_text)
        self.assertIn("Masked-AE", guide_text)

        with ablation_json.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertIn("ablations", payload)
        self.assertEqual(
            set(payload["ablations"].keys()),
            {"detector_heterogeneity", "privacy_epsilon_sweep", "clique_k_tau_sim", "train_contamination"},
        )

        with ablation_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreaterEqual(len(rows), 20)
        ablations_seen = {r["ablation"] for r in rows}
        self.assertEqual(
            ablations_seen,
            {"detector_heterogeneity", "privacy_epsilon_sweep", "clique_k_tau_sim", "train_contamination"},
        )


if __name__ == "__main__":
    unittest.main()
