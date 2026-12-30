"""Phase 1 verification suite for SentinelFL features, dataset audit, and non-IID partitioning."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinelfl.features import (  # noqa: E402
    FEATURE_GROUPS,
    FEATURE_TO_GROUP,
    GROUP_INDICES,
    GROUP_NAMES,
    LABEL_COLUMN,
    RAW_FEATURE_NAMES,
    FeaturePreprocessor,
    clean_features,
    validate_feature_groups,
)
from sentinelfl.partitioning import (  # noqa: E402
    BENIGN_LABEL,
    HOLDOUT_ATTACK_CLASSES,
    ORG_DETECTORS,
    ORG_IDS,
    SCENARIO_NAMES,
    build_epoch_stream,
    load_sample_dataset,
    partition_benign_non_iid,
    resolve_sample_path,
)


class TestPhase1Features(unittest.TestCase):
    def test_39_features_mapped_across_8_groups(self) -> None:
        validate_feature_groups()
        self.assertEqual(len(RAW_FEATURE_NAMES), 39)
        self.assertEqual(len(FEATURE_GROUPS), 8)
        self.assertEqual(len(GROUP_NAMES), 8)

        all_mapped = [f for feats in FEATURE_GROUPS.values() for f in feats]
        self.assertEqual(len(all_mapped), 39)
        self.assertEqual(len(set(all_mapped)), 39)
        self.assertEqual(set(all_mapped), set(RAW_FEATURE_NAMES))
        self.assertEqual(set(FEATURE_TO_GROUP.keys()), set(RAW_FEATURE_NAMES))

        all_indices = [idx for idxs in GROUP_INDICES.values() for idx in idxs]
        self.assertEqual(len(all_indices), 39)
        self.assertEqual(set(all_indices), set(range(39)))

    def test_clean_features_and_preprocessor_no_nan_inf(self) -> None:
        rng = np.random.default_rng(123)
        X_raw = rng.uniform(0.0, 100.0, size=(32, 39)).astype(np.float32)
        X_raw[0, 3] = np.inf   # Rate
        X_raw[1, 3] = -np.inf
        X_raw[2, 10] = np.nan
        X_raw[:, 19] = 0.0     # Constant column to exercise std_floor

        cleaned = clean_features(X_raw, apply_log1p=True)
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertEqual(cleaned.shape, (32, 39))
        self.assertTrue(np.all(np.isfinite(cleaned)))

        pre = FeaturePreprocessor(std_floor=1e-6, apply_log1p=True)
        X_train_scaled = pre.fit_transform(X_raw[:20])
        X_test_scaled = pre.transform(X_raw[20:])

        self.assertEqual(X_train_scaled.dtype, np.float32)
        self.assertEqual(X_test_scaled.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(X_train_scaled)))
        self.assertTrue(np.all(np.isfinite(X_test_scaled)))
        self.assertTrue(np.all(pre.scale_ >= np.float32(1e-6)))


class TestPhase1DatasetAndPartitioning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit_path = ROOT / "data" / "dataset_audit.json"
        cls.sample_path = resolve_sample_path(ROOT / "data" / "ciciot2023_sample.csv.gz")
        cls.artifact_path = ROOT / "data" / "ciciot2023_partitions.npz"
        cls.df = load_sample_dataset(cls.sample_path)
        cls.dataset = partition_benign_non_iid(
            df=cls.df,
            seed=42,
            artifact_path=cls.artifact_path,
            use_cache=True,
        )
        cls.stream = build_epoch_stream(
            dataset=cls.dataset,
            seed=42,
            epoch_size=200,
            epochs_per_scenario=4,
            attack_fraction=0.35,
        )

    def test_dataset_audit_and_sample_integrity(self) -> None:
        self.assertTrue(self.audit_path.exists(), "data/dataset_audit.json missing")
        with self.audit_path.open("r", encoding="utf-8") as fh:
            audit = json.load(fh)

        self.assertEqual(audit["num_files"], 63)
        self.assertEqual(audit["num_features"], 39)
        self.assertGreater(audit["total_rows"], 45_000_000)
        self.assertIn(BENIGN_LABEL, audit["label_counts"])

        self.assertEqual(len(self.df), 400_000)
        self.assertEqual(len(self.df.columns), 40)
        self.assertIn(LABEL_COLUMN, self.df.columns)

        label_counts = self.df[LABEL_COLUMN].value_counts()
        self.assertEqual(int(label_counts[BENIGN_LABEL]), 135_000)
        self.assertEqual(len(label_counts), 34)
        for holdout_cls in HOLDOUT_ATTACK_CLASSES:
            self.assertIn(holdout_cls, label_counts.index)

        feat_arr = self.df.loc[:, list(RAW_FEATURE_NAMES)].to_numpy(dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(feat_arr)), "Sample dataset contains NaN or inf")

    def test_disjoint_splits_and_benign_only_train_val(self) -> None:
        self.dataset.verify_disjointness()
        labels = self.df[LABEL_COLUMN].to_numpy()

        all_indices: set[int] = set()
        total_benign_assigned = 0
        for org_id in ORG_IDS:
            for split in ("train", "val", "test"):
                idx = self.dataset.org_splits[org_id][split]
                self.assertGreater(len(idx), 0, f"Empty {org_id}/{split}")
                idx_set = set(idx.tolist())
                self.assertEqual(len(idx_set), len(idx), f"Duplicates in {org_id}/{split}")
                self.assertTrue(
                    all_indices.isdisjoint(idx_set),
                    f"Overlap detected in {org_id}/{split}",
                )
                all_indices.update(idx_set)
                total_benign_assigned += len(idx)

                split_labels = labels[idx]
                self.assertTrue(
                    np.all(split_labels == BENIGN_LABEL),
                    f"Non-benign label leaked into {org_id}/{split}",
                )

        self.assertEqual(total_benign_assigned, 135_000)

    def test_non_iid_org_distributions(self) -> None:
        profiles = self.dataset.org_profiles
        self.assertEqual(set(profiles.keys()), set(ORG_IDS))

        mean_rates = [profiles[org]["mean_Rate"] for org in ORG_IDS]
        mean_tcp = [profiles[org]["mean_TCP"] for org in ORG_IDS]
        mean_udp = [profiles[org]["mean_UDP"] for org in ORG_IDS]

        # Ensure genuine spread across orgs (non-IID baselines)
        self.assertGreater(max(mean_rates) / max(min(mean_rates), 1e-6), 5.0)
        self.assertGreater(max(mean_tcp) - min(mean_tcp), 0.25)
        self.assertGreater(max(mean_udp) - min(mean_udp), 0.25)

        # Every pair of orgs must differ measurably in normalized feature space
        pre = FeaturePreprocessor().fit(
            np.vstack([self.dataset.get_org_features(org, "train") for org in ORG_IDS])
        )
        centroids = {
            org: pre.transform(self.dataset.get_org_features(org, "train")).mean(axis=0)
            for org in ORG_IDS
        }
        for i, org_a in enumerate(ORG_IDS):
            for org_b in ORG_IDS[i + 1 :]:
                dist = float(np.linalg.norm(centroids[org_a] - centroids[org_b]))
                self.assertGreater(dist, 0.5, f"{org_a} and {org_b} centroids too close: {dist}")

    def test_epoch_stream_scenarios_disjoint_and_deterministic(self) -> None:
        self.assertEqual(len(self.stream), 16)
        scenarios_seen = {ep.scenario for ep in self.stream}
        self.assertEqual(scenarios_seen, set(SCENARIO_NAMES))

        # Collect train+val indices to verify zero leakage into stream
        train_val_indices: set[int] = set()
        for org_id in ORG_IDS:
            train_val_indices.update(self.dataset.org_splits[org_id]["train"].tolist())
            train_val_indices.update(self.dataset.org_splits[org_id]["val"].tolist())

        stream_indices: set[int] = set()
        for ep in self.stream:
            self.assertEqual(set(ep.orgs.keys()), set(ORG_IDS))
            for org_id, org_ep in ep.orgs.items():
                self.assertEqual(len(org_ep.row_indices), 200)
                self.assertEqual(org_ep.X.shape, (200, 39))
                self.assertEqual(org_ep.labels.shape, (200,))
                self.assertEqual(org_ep.detector_type, ORG_DETECTORS[org_id])
                self.assertTrue(np.all(np.isfinite(org_ep.X)))

                idx_set = set(org_ep.row_indices.tolist())
                self.assertEqual(len(idx_set), 200)
                self.assertTrue(
                    train_val_indices.isdisjoint(idx_set),
                    f"Train/val leakage in epoch {ep.epoch_id} {org_id}",
                )
                self.assertTrue(
                    stream_indices.isdisjoint(idx_set),
                    f"Duplicate row across stream in epoch {ep.epoch_id} {org_id}",
                )
                stream_indices.update(idx_set)

            if ep.scenario == "A_benign_drift":
                self.assertFalse(ep.ground_truth_coordinated)
                for org_ep in ep.orgs.values():
                    self.assertFalse(org_ep.is_attack)
                    self.assertTrue(np.all(org_ep.labels == BENIGN_LABEL))

            elif ep.scenario == "B_shared_attack":
                self.assertTrue(ep.ground_truth_coordinated)
                attacked = [o for o in ep.orgs.values() if o.is_attack]
                self.assertGreaterEqual(len(attacked), 3)
                self.assertEqual(len({o.attack_category for o in attacked}), 1)
                self.assertEqual({o.detector_type for o in attacked}, {"isolation_forest", "pca_spe"})

            elif ep.scenario == "C_concurrent_unrelated":
                self.assertFalse(ep.ground_truth_coordinated)
                if_fam = {ep.orgs[o].attack_family for o in ("org_1", "org_2")}
                pca_fam = {ep.orgs[o].attack_family for o in ("org_4", "org_5")}
                self.assertEqual(if_fam, {"DDOS"})
                self.assertTrue(pca_fam.issubset({"RECON", "SPOOFING"}))
                self.assertTrue(if_fam.isdisjoint(pca_fam))

            elif ep.scenario == "D_unseen_holdout":
                self.assertTrue(ep.ground_truth_coordinated)
                attacked = [o for o in ep.orgs.values() if o.is_attack]
                self.assertGreaterEqual(len(attacked), 3)
                self.assertEqual({o.detector_type for o in attacked}, {"isolation_forest", "pca_spe"})
                for o in attacked:
                    self.assertIn(o.attack_category, HOLDOUT_ATTACK_CLASSES)

        # Determinism check for fixed seed=42
        stream_repeat = build_epoch_stream(
            dataset=self.dataset,
            seed=42,
            epoch_size=200,
            epochs_per_scenario=4,
            attack_fraction=0.35,
        )
        self.assertEqual(len(stream_repeat), len(self.stream))
        for ep1, ep2 in zip(self.stream, stream_repeat):
            self.assertEqual(ep1.scenario, ep2.scenario)
            for org_id in ORG_IDS:
                np.testing.assert_array_equal(
                    ep1.orgs[org_id].row_indices,
                    ep2.orgs[org_id].row_indices,
                )
                np.testing.assert_array_equal(
                    ep1.orgs[org_id].X,
                    ep2.orgs[org_id].X,
                )


if __name__ == "__main__":
    unittest.main()
