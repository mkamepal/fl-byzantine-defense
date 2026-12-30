"""Phase 1 membership, protection, participation and reporting."""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord
from flwr.serverapp.strategy import FedAvg
from openpyxl import load_workbook

import run
from fl_defense.aggregation.logged_fedavg import LoggedFedAvg
from fl_defense.attacks.config import AttackConfig, assign_attacks
from fl_defense.attacks.datasets import prepare_attack_datasets
from fl_defense.attacks.model_replacement import load_assignment
from fl_defense.client_app import client_info
from fl_defense.data import cifar10
from fl_defense.data.client_identity import (
    client_role, get_trusted_client_ids, is_trusted_client, trusted_client_summary,
)
from fl_defense.data.partition_summary import prepare_partition_summary
from fl_defense.detection.clustering import ClusteringConfig, ClusteringDefense
from fl_defense.detection.combined import CombinedDefense
from fl_defense.detection.defense_config import DefenseConfig
from fl_defense.detection.parameters import model_schema
from fl_defense.detection.validation import TrustedEvaluator
from fl_defense.utils.defense_excel import COLUMNS
from fl_defense.utils.experiment_config import validate_experiment_config
from fl_defense.utils.tensorboard import ExperimentLogger
from fl_defense.utils.weight_archive import WeightArchive
from test_defense import tiny_model
from test_defense_integration import ModelGrid
from test_tensorboard import events, value


def experiment(heads=5, malicious=0):
    return {"num-clients": 15, "num-server-rounds": 2, "trusted-head-count": heads,
            "fraction-train": 1.0, "attacks-enabled": True, "attacks-num-malicious": malicious,
            "attacks-enabled-types": '["label_flip","backdoor","model_replacement"]',
            "attacks-distribution": '{"label_flip":0.4,"backdoor":0.3,"model_replacement":0.3}'}


class TrustedHeadTests(unittest.TestCase):
    def test_membership_and_deterministic_scenarios(self):
        for heads in (1, 3, 5):
            trusted = get_trusted_client_ids(15, heads)
            self.assertEqual(list(trusted), [f"client_{i}" for i in range(heads)])
            for i in range(15):
                role = "trusted_head" if i < heads else "client"
                self.assertEqual(client_role(i, heads), role)
                self.assertEqual(client_info(i, trusted_head_count=heads)["role"], role)
                self.assertEqual(is_trusted_client(f"client_{i}", trusted), i < heads)
            for malicious in (0, 3, 5, 7, 9):
                with self.subTest(heads=heads, malicious=malicious):
                    config = experiment(heads, malicious)
                    validate_experiment_config(config)
                    settings = AttackConfig.from_config(config)
                    args = (15, settings, "client_0", trusted)
                    assignments, report = assign_attacks(*args)
                    self.assertEqual((assignments, report), assign_attacks(*args))
                    self.assertEqual(report["protected_clients"], list(trusted))
                    self.assertEqual(report["eligible_clients"], 15 - heads)
                    self.assertEqual(len(assignments), malicious)
                    self.assertTrue(set(trusted).isdisjoint(assignments))
                    if heads == 1:
                        self.assertEqual(assign_attacks(15, settings), (assignments, report))

    def test_preflight_and_legacy(self):
        for invalid in (True, False, 0, -1, 3.0, "5", 15, 16):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "trusted-head-count"):
                validate_experiment_config(experiment(invalid))
        for key in ("attacks-head-client", "clustering-head-client"):
            with self.assertRaisesRegex(ValueError, key):
                validate_experiment_config({**experiment(), key: "client_5"})
        with self.assertRaisesRegex(ValueError, "fraction-train"):
            validate_experiment_config({**experiment(), "fraction-train": .99})
        with self.assertRaisesRegex(ValueError, "10 are eligible"):
            validate_experiment_config({**experiment(5, 11), "attacks-max-fake-ratio": 1.})
        with self.assertRaisesRegex(ValueError, "permits 6"):
            validate_experiment_config({**experiment(5, 7), "attacks-max-fake-ratio": .4})
        legacy = experiment(1, 100)
        del legacy["trusted-head-count"]
        legacy["fraction-train"] = .5
        resolved = run.prepare_run_config({"simulation": {"num-supernodes": 15}, "training": legacy},
                                          Path(run.__file__).parent)
        self.assertEqual(resolved["training"]["trusted-head-count"], 1)
        source = {"simulation": {"num-supernodes": 15}, "training": experiment()}
        override = run.prepare_run_config(source, Path(run.__file__).parent, clients=5, trusted_head_count=3)
        self.assertEqual(override["training"]["trusted-head-count"], 3)
        self.assertEqual(source["training"]["trusted-head-count"], 5)
        with self.assertRaisesRegex(ValueError, "regular client"):
            run.prepare_run_config({"simulation": {"num-supernodes": 15}, "training": experiment()},
                                   Path(run.__file__).parent, clients=5)

    def test_saved_assignments_and_independent_partitions(self):
        raw = np.zeros((600, 32, 32, 3), dtype=np.uint8)
        labels = np.arange(len(raw)) % 10
        trusted = get_trusted_client_ids(15, 5)
        self.assertIn("33.33%", trusted_client_summary(15, trusted))
        self.addCleanup(cifar10._partition_plan.cache_clear)
        with tempfile.TemporaryDirectory() as root, \
                patch.object(cifar10, "_load_local_training_data", return_value=(raw, labels)), \
                patch("fl_defense.data.partition_summary._load_local_training_data", return_value=(raw, labels)), \
                patch("fl_defense.utils.image_previews.log_labeled_previews"):
            config = {**experiment(5, 9), "dataset-dir": root}
            with ExperimentLogger(root, 3, config, "test") as logger:
                path = logger.run_dir / "partition_summary.csv"
                with redirect_stdout(io.StringIO()) as output:
                    prepare_partition_summary(config, 15, 3, path)
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                for i, row in enumerate(rows):
                    self.assertEqual(row["role"], client_role(i, 5))
                    self.assertIn(f"Client ID: client_{i} ({row['role']})", output.getvalue())
                for split in ("train", "validation"):
                    self.assertEqual(len({row[f"{split}_indices_sha256"] for row in rows}), 15)
                overlays = prepare_attack_datasets(logger, config)
                args = overlays, AttackConfig.from_config(config), 15, "client_0", trusted
                manifest = load_assignment(*args)
                self.assertEqual(manifest["effective_num_malicious"], 9)
                for entry in manifest["clients"][:5]:
                    self.assertIsNone(entry["attack"])
                    self.assertEqual(entry["poisoned_samples"], 0)
                manifest["protected_clients"].pop()
                (logger.run_dir / "attacks/assignment_and_poisoning.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "manifest"):
                    load_assignment(*args)


class ParticipationTests(unittest.TestCase):
    def setUp(self):
        try:
            from flwr.supercore.task_identity import TaskIdentity
        except ImportError:
            return
        for name, setting in (("_run_id", 99), ("_task_id", 1), ("_node_id", 0)):
            fixture = patch.object(TaskIdentity, name, setting)
            fixture.start()
            self.addCleanup(fixture.stop)

    def test_invalid_trusted_replies_abort_before_archive_and_fedavg(self):
        model = tiny_model()
        grid = ModelGrid(model, ids=range(6))
        config = {"num-clients": 6, "trusted-head-count": 3, "num-server-rounds": 4}
        for problem in ("missing", "duplicate", "schema", "nonfinite", "metrics", "identity"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as root, \
                    ExperimentLogger(root, 99, config, model.name) as logger:
                archive = WeightArchive(logger.run_dir, 6, model, 3)
                strategy = LoggedFedAvg(logger, 6, archive, training_schema=grid.schema)
                requests = strategy.configure_train(4, ArrayRecord(model.get_weights()), ConfigRecord(), grid)
                replies = grid.send_and_receive(requests)
                target = next(m for m in replies if m.content["client-info"]["partition-id"] == 2)
                if problem == "missing":
                    replies.remove(target)
                    replies[0].content["client-info"]["role"] = "trusted_head"
                elif problem == "duplicate":
                    replies.append(target)
                elif problem == "schema":
                    target.content["client-info"]["weight-schema"] = "incorrect"
                elif problem == "nonfinite":
                    weights = target.content["arrays"].to_numpy_ndarrays()
                    weights[0].flat[0] = np.nan
                    target.content["arrays"] = ArrayRecord(weights)
                elif problem == "metrics":
                    target.content["metrics"]["num-examples"] = 0
                else:
                    target.content["client-info"]["client-id"] = "client_5"
                with patch.object(FedAvg, "aggregate_train") as aggregate, \
                        self.assertRaisesRegex(ValueError, r"(?s)Round 4.*client_2 : (Missing|Duplicate|Invalid)"):
                    strategy.aggregate_train(4, replies)
                aggregate.assert_not_called()
                self.assertIsNone(archive.baseline)
                self.assertFalse(list(archive.run_dir.glob("*_client_*.npz")))

    def test_multi_head_diagnostics_preserve_fedavg_and_log_completed_rounds(self):
        model = tiny_model()
        evaluator = TrustedEvaluator(model, np.array([[1, 0], [-1, 0]], np.float32),
                                     np.array([0, 1]), 2, "synthetic")
        aggregated = []
        for mode in ("single_head", "multi_head_median"):
            config = {"num-clients": 6, "trusted-head-count": 3, "num-server-rounds": 2,
                      "clustering-enabled": True, "direction-measurement-mode": mode}
            grid = ModelGrid(model, ids=range(6))
            with tempfile.TemporaryDirectory() as root, ExperimentLogger(root, 99, config, model.name) as logger:
                clustering = ClusteringDefense(model_schema(model), ClusteringConfig(n_components=2, min_cluster_size=2))
                combined = CombinedDefense(evaluator, DefenseConfig.from_config(config))
                strategy = LoggedFedAvg(logger, 6, clustering_defense=clustering, combined_defense=combined)
                result = strategy.start(grid=grid, initial_arrays=ArrayRecord(model.get_weights()), num_rounds=2)
                aggregated.append(result.arrays.to_numpy_ndarrays())
                if mode == "single_head":
                    continue
                logger.flush()
                reader = events(logger.run_dir)
                tag = "detection/multi_head_direction"
                self.assertEqual(len(reader.Tensors(f"{tag}/heatmap")), 2)
                for plot in ("group_medians", "group_std", "client_medians", "signed_deviations",
                             "boxplots", "extremes"):
                    image = logger.run_dir / "defense" / f"direction_{plot}.png"
                    self.assertTrue(image.read_bytes().startswith(b"\x89PNG"))
                    self.assertEqual([event.step for event in reader.Tensors(f"{tag}/{plot}")], [2])
                for group in ("trusted", "benign"):
                    self.assertEqual(len(reader.Tensors(f"{tag}/groups/{group}/median_angle")), 2)
                    self.assertEqual(len(reader.Tensors(f"{tag}/groups/{group}/std_angle")), 2)
                self.assertNotIn(f"{tag}/groups/fake/median_angle", reader.Tags()["tensors"])
                for rnd in (1, 2):
                    path = logger.run_dir / "defense" / f"round_{rnd:03d}"
                    data = json.loads(path.with_suffix(".json").read_text())
                    self.assertEqual(data, strategy.completed_defense_rounds[rnd])
                    self.assertTrue(path.with_name(path.name + "_direction.png").read_bytes().startswith(b"\x89PNG"))
                    row = data["clients"]["client_1"]["multi_head_direction"]
                    self.assertIsNone(row["angles_to_trusted"]["client_1"])
                    for key in ("mean_angle", "median_angle", "std_angle", "minimum_angle",
                                "maximum_angle", "valid_comparisons", "signed_deviation", "absolute_deviation"):
                        self.assertEqual(len(reader.Tensors(f"{tag}/client_1/{key}")), 2)
        for single, multi in zip(*aggregated, strict=True):
            np.testing.assert_allclose(single, multi, atol=1e-7)

    def test_two_rounds_five_heads_roles_scores_and_archives(self):
        model = tiny_model()
        grid = ModelGrid(model, ids=range(15))
        config = {**experiment(), "attacks-enabled": False, "clustering-enabled": True}
        evaluator = TrustedEvaluator(model, np.array([[1, 0], [-1, 0]], np.float32),
                                     np.array([0, 1]), 2, "synthetic")
        with tempfile.TemporaryDirectory() as root, ExperimentLogger(root, 99, config, model.name) as logger:
            archive = WeightArchive(logger.run_dir, 15, model, 5)
            clustering = ClusteringDefense(model_schema(model), ClusteringConfig(n_components=2, min_cluster_size=2))
            strategy = LoggedFedAvg(logger, 15, archive, clustering, combined_defense=CombinedDefense(evaluator))
            with self.assertLogs("flwr", level="INFO") as logs:
                strategy.start(grid=grid, initial_arrays=ArrayRecord(model.get_weights()), num_rounds=2)
            self.assertEqual(sum("Received trusted clients : 5" in line for line in logs.output), 2)
            saved = json.loads((logger.run_dir / "config.json").read_text())
            self.assertEqual(saved["trusted_client_ids"], list(get_trusted_client_ids(15, 5)))
            reader = events(logger.run_dir)
            # ModelGrid deliberately reports the old single-head roles.
            self.assertIn("Role: trusted_head", value(reader, "clients/client_4/identity").item().decode())
            self.assertIn("Role: client", value(reader, "clients/client_5/identity").item().decode())
            for rnd, record in strategy.completed_defense_rounds.items():
                self.assertEqual(record["head_client"], "client_0")
                self.assertEqual(record["clients"]["client_2"]["direction"]["score"], 0)
                self.assertGreater(record["clients"]["client_2"]["direction"]["angle"], 90.)
                shifts = json.loads((archive.run_dir / f"round_{rnd:03d}_weight_shifts.json").read_text())
                self.assertEqual({c["client_id"]: c["role"] for c in shifts["clients"]}, saved["client_roles"])
            book = load_workbook(strategy.defense_excel.path, read_only=True)
            try:
                settings = dict(list(book["Configuration"].values)[1:])
                self.assertEqual(settings["Trusted Head Count"], 5)
                self.assertEqual(settings["Trusted Head IDs"], ", ".join(saved["trusted_client_ids"]))
                self.assertEqual(settings["Total Clients"], 15)
                self.assertEqual(settings["Regular Client Count"], 10)
                self.assertEqual(settings["Attack Eligible Client Count"], 10)
                self.assertEqual(settings["Primary Reference Client"], "client_0")
                for sheet in COLUMNS:
                    header, *rows = book[sheet].values
                    self.assertEqual(header[-1], "Client Role")
                    self.assertEqual(len(rows), 30)
                    for row in rows:
                        self.assertEqual(row[-1], saved["client_roles"][row[1]])
            finally:
                book.close()
