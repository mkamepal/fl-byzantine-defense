"""Phase 3 scalar geometry, shadow/enforce isolation, reporting and historical replay."""

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import load_workbook

from fl_defense.detection.defense_config import DefenseConfig
from fl_defense.detection.direction import measure_multi_head_direction
from fl_defense.detection.dynamic_direction import (
    calculate_dynamic_direction_cutoff, calculate_trusted_direction_statistics,
    detect_dynamic_direction, score_dynamic_direction,
)
from fl_defense.utils.defense_confusion import build_reports
from fl_defense.utils.defense_excel import DefenseExcel
from fl_defense.utils.direction_evaluation import evaluation_metrics, pooled_report
from fl_defense.utils.direction_reporting import complete_direction_report
from fl_defense.utils.experiment_config import validate_experiment_config
from test_multi_head_direction import config_for, synthetic_reporting, synthetic_round


def settings(mode="shadow", malicious=3, heads=5, **overrides):
    return {**config_for(heads, malicious), "direction-detection-mode": mode, **overrides}


def rows(page):
    header, *values = page.values
    return [dict(zip(header, row, strict=True)) for row in values]


class DynamicDirectionTests(unittest.TestCase):
    def test_preflight_and_legacy_defaults(self):
        self.assertEqual(DefenseConfig.from_config({}).direction_detection_mode, "legacy")
        validate_experiment_config(settings("enforce", heads=3, **{
            "direction-min-spread-degrees": 0., "partition-method": "dirichlet"}))
        for field, invalid in {
            "direction-detection-mode": ("unknown", False),
            "direction-cutoff-method": ("modified_z",),
            "direction-measurement-mode": ("single_head",),
            "direction-reference": ("unweighted_all_client_mean",),
            "trusted-head-count": (1, 2), "trust-enabled": (False,), "clustering-enabled": (False,),
            "fraction-train": (.8,), "direction-save-cutoff-analysis": (1, "yes"),
            "direction-mad-multiplier": (True, 0., -1, math.inf, math.nan),
            "direction-min-spread-degrees": (False, -1., 181., math.inf, math.nan),
        }.items():
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    validate_experiment_config({**settings(), field: value})

    def test_trusted_only_raw_mad_and_leave_one_out(self):
        for n in (3, 4, 5, 7):
            cfg = settings(heads=n)
            record = synthetic_round(cfg)
            heads = record["trusted_client_ids"]
            data = {cid: c["multi_head_direction"] for cid, c in record["clients"].items()}
            for cid in heads:
                self.assertIsNone(data[cid]["angles_to_trusted"][cid])
                self.assertEqual(data[cid]["valid_comparisons"], n - 1)
            medians = np.array([np.median([data[cid]["angles_to_trusted"][h] for h in heads if h != cid])
                                for cid in heads])
            stats = calculate_trusted_direction_statistics(data, heads)
            self.assertEqual(stats["trusted_median"], np.median(medians))
            deviations = np.abs(medians - np.median(medians))
            self.assertEqual(stats["raw_mad"], np.median(deviations))
            np.testing.assert_array_equal(list(stats["trusted_absolute_deviations"].values()), deviations)
            for cid in data.keys() - set(heads):
                data[cid]["median_angle"] = 180.
            changed, _ = detect_dynamic_direction(data, heads, multiplier=3., minimum_spread=.5)
            self.assertEqual(changed["dynamic_cutoff"], record["dynamic_direction"]["dynamic_cutoff"])
        self.assertIn("client_0", synthetic_round(settings())["dynamic_direction"]["trusted_failures"])

    def test_spread_floor_boundary_negative_and_zero(self):
        for mad, floor, expected, active in [(0., 0., 0., False), (0., .5, .5, True),
                                              (.25, .5, .5, True), (.5, .5, .5, False), (2., .5, 2., False)]:
            cutoff = calculate_dynamic_direction_cutoff(100., mad, 3., floor)
            self.assertEqual(cutoff["effective_spread"], expected)
            self.assertEqual(cutoff["minimum_spread_activated"], active)
            boundary = 100. + 3 * expected
            self.assertEqual(cutoff["dynamic_cutoff"], boundary)
            for angle, score in [(1., 1), (boundary, 1), (math.nextafter(boundary, 180.), 0)]:
                row = score_dynamic_direction({"valid": True, "median_angle": angle}, cutoff)
                self.assertEqual(row["score"], score)
                self.assertEqual(row["signed_deviation"], angle - 100.)
                self.assertEqual(row["absolute_deviation"], abs(angle - 100.))
                self.assertEqual(row["cutoff_excess"], angle - boundary)
                self.assertEqual(row["distance_to_cutoff"], boundary - angle)
                self.assertEqual(row["normalized_deviation"], (angle - 100.) / expected if expected else None)

    def test_clipping_and_warning(self):
        heads = ("client_0", "client_1", "client_2")
        data = measure_multi_head_direction(dict(zip(heads, np.eye(3), strict=True)), heads)
        for floor in (30., 31.):
            with self.assertLogs("flwr", "WARNING") as logs:
                stats, _ = detect_dynamic_direction(data, heads, multiplier=3., minimum_spread=floor)
            self.assertIn("180", logs.output[0])
            self.assertEqual(stats["dynamic_cutoff"], 180.)
            self.assertEqual(stats["cutoff_clipped"], floor > 30)
            self.assertEqual(stats["unclipped_cutoff"], 90 + 3 * floor)
            self.assertEqual(score_dynamic_direction({"median_angle": 180., "valid": True}, stats)["score"], 1)

    def test_missing_invalid_or_incomplete_trusted(self):
        heads = ("client_0", "client_1", "client_2")
        vectors = dict(zip(heads, np.eye(3), strict=True))
        for bad in ([1], [0, 0, 0], [0, 1e-13, 0], [math.nan, 1, 0]):
            with self.assertRaises(ValueError):
                measure_multi_head_direction({**vectors, "client_1": bad}, heads)
        data = measure_multi_head_direction(vectors, heads)
        for change in ({"valid": False}, {"valid_comparisons": 1}, {"median_angle": math.inf},
                       {"angles_to_trusted": {}}, {"angles_to_trusted": dict.fromkeys(heads, 0.)}):
            with self.assertRaisesRegex(ValueError, "client_1"):
                calculate_trusted_direction_statistics({**data, "client_1": {**data["client_1"], **change}}, heads)
        del data["client_1"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            calculate_trusted_direction_statistics(data, heads)

    def test_modes_trust_and_no_labels(self):
        baseline = synthetic_round(config_for())
        self.assertEqual(baseline, synthetic_round(settings("legacy")))
        shadow = synthetic_round(settings())
        enforce = synthetic_round(settings("enforce"))
        self.assertEqual(shadow, synthetic_round(settings(malicious=0)))
        self.assertTrue(any(c["final_selection_changed"] for c in shadow["clients"].values()))
        for cid, c in shadow["clients"].items():
            self.assertNotIn("ground_truth", c)
            other = enforce["clients"][cid]
            legacy = baseline["clients"][cid]
            fixed = sum(c[k]["score"] for k in ("clustering", "magnitude", "validation"))
            self.assertEqual(c["legacy_trust_score"], legacy["trust_score"])
            self.assertEqual(c["dynamic_trust_score"], (fixed + c["dynamic_direction_score"]) / 4)
            self.assertEqual(c["selected"], legacy["selected"])
            self.assertEqual(c["direction"], legacy["direction"])
            self.assertEqual(other["direction"]["score"], c["dynamic_direction_score"])
            self.assertEqual(other["trust_score"], c["dynamic_trust_score"])
            self.assertEqual(other["selected"], c["dynamic_trust_score"] >= .51)
            self.assertEqual(other["selected"], c["dynamic_selected"])
            self.assertEqual(other["legacy_direction_score"], legacy["direction"]["score"])
        for n in (0, 3, 5, 7, 9):
            with tempfile.TemporaryDirectory() as folder:
                meta, classes = synthetic_reporting(folder, settings(malicious=n))
                labeled = deepcopy(shadow)
                complete_direction_report(labeled, classes)
                self.assertEqual(labeled["dynamic_direction"], shadow["dynamic_direction"])
                for cid, c in labeled["clients"].items():
                    for field in ("selected", "dynamic_direction", "dynamic_selected", "trust_score"):
                        self.assertEqual(c[field], shadow["clients"][cid][field])
                for result in labeled["direction_evaluation"].values():
                    self.assertEqual(result["fake_count"], n)
                    self.assertEqual(result["benign_count"], 10 - n)
                    self.assertEqual(result["valid_count"], 10)
                self.assertEqual(meta["Dynamic Direction Used For Aggregation"], False)

    def test_invalid_exclusions_and_legacy_preservation(self):
        for mode in ("shadow", "enforce"):
            cfg = settings(mode, **{"trust-threshold": 0.})
            record = synthetic_round(cfg, zero_client="client_10")
            with tempfile.TemporaryDirectory() as folder:
                meta, classes = synthetic_reporting(folder, cfg)
                complete_direction_report(record, classes)
                client = record["clients"]["client_10"]
                self.assertTrue(client["legacy_selected"])
                self.assertFalse(client["dynamic_selected"])
                self.assertIsNone(client["dynamic_trust_score"])
                self.assertIsNone(client["dynamic_direction_score"])
                self.assertIsNone(client["dynamic_direction"]["median_angle"])
                self.assertTrue(client["dynamic_direction"]["invalid_reason"])
                self.assertEqual(client["selected"], mode == "shadow")
                self.assertEqual(client["trust_score"] is None, mode == "enforce")
                self.assertEqual(client["classifications"]["dynamic_combined"], "Invalid")
                self.assertEqual(record["direction_evaluation"]["dynamic_direction"]["coverage"], .9)
                self.assertEqual(record["direction_evaluation"]["actual_combined"]["invalid_count"],
                                 int(mode == "enforce"))
                reports = build_reports({1: record}, {}, 15)
                self.assertEqual(reports["direction"]["overall"]["observations"], 15 - int(mode == "enforce"))
                DefenseExcel(folder, meta).save({1: record})
                DefenseExcel(folder, meta).save({1: record})

    def test_empty_shadow_does_not_abort(self):
        # Only the legacy primary reference passes all four components here.
        from unittest.mock import patch
        from fl_defense.detection.validation import score_validation

        def head_only(results, head, **kwargs):
            rows = score_validation(results, head, **kwargs)
            for cid, row in rows.items():
                row["score"] = int(cid == head)
            return rows

        with patch("fl_defense.detection.combined.score_validation", side_effect=head_only):
            with self.assertLogs("flwr", "WARNING"):
                r = synthetic_round(settings(**{"trust-threshold": 1.}))
            self.assertFalse(any(c["dynamic_selected"] for c in r["clients"].values()))
            self.assertTrue(r["clients"]["client_0"]["selected"])
            with self.assertRaisesRegex(ValueError, "selected no clients"):
                synthetic_round(settings("enforce", **{"trust-threshold": 1.}))

    def test_metrics_and_missing_classes(self):
        m = evaluation_metrics(2, 3, 1, 4, 5, 6)
        for key, expected in dict(accuracy=.5, precision=2/3, recall=1/3, f1=4/9, fpr=.25,
                                  fnr=2/3, specificity=.75, balanced_accuracy=(1/3+.75)/2, coverage=10/11).items():
            self.assertAlmostEqual(m[key], expected)
        empty = evaluation_metrics(0, 10, 0, 0, 10, 0)
        for key in ("precision", "recall", "fnr", "f1", "balanced_accuracy"):
            self.assertIsNone(empty[key])
        self.assertIsNone(evaluation_metrics(0, 0, 0, 0, 0, 0)["coverage"])

    def test_workbook_roundtrip_sensitivity_and_pooled_counts(self):
        for n in (0, 3, 9):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as folder:
                cfg = settings(malicious=n)
                meta, classes = synthetic_reporting(folder, cfg)
                history = {}
                for rnd in range(1, 4):
                    r = synthetic_round(cfg, rnd, zero_client="client_10" if rnd == 2 else None)
                    complete_direction_report(r, classes, history.get(rnd-1))
                    json.dumps(r, allow_nan=False)
                    history[rnd] = r
                    writer = DefenseExcel(folder, meta)
                    writer.save({rnd: r})
                    active = next(v for v in r["cutoff_sensitivity"] if (v["multiplier"], v["minimum_spread"]) == (3., .5))
                    self.assertEqual(active["dynamic_cutoff"], r["dynamic_direction"]["dynamic_cutoff"])
                    for key in ("tp", "tn", "fp", "fn", "invalid_count", "recall", "f1"):
                        self.assertEqual(active[key], r["direction_evaluation"]["dynamic_direction"][key])
                writer.save(history)
                pooled = pooled_report(list(history.values()))
                book = load_workbook(writer.path)
                try:
                    for title, count in (("Scores", 45), ("Direction", 45), ("Dynamic Cutoff", 3),
                                         ("Direction Evaluation", 33), ("Cutoff Sensitivity", 855),
                                         ("Pooled Evaluation", 11), ("Pooled Sensitivity", 285),
                                         ("Client Direction Summary", 15)):
                        self.assertEqual(book[title].max_row - 1, count)
                        self.assertTrue(book[title].auto_filter.ref and book[title].freeze_panes)
                    cutoffs = rows(book["Dynamic Cutoff"])
                    self.assertIsNone(cutoffs[0]["Previous Round Cutoff"])
                    for prev, cur in zip(cutoffs[:-1], cutoffs[1:], strict=True):
                        self.assertEqual(cur["Previous Round Cutoff"], prev["Effective Dynamic Cutoff"])
                    for d, s in zip(rows(book["Direction"]), rows(book["Scores"]), strict=True):
                        self.assertEqual(s["Active Direction Score"], d["Legacy Direction Score"])
                        self.assertEqual(s["Dynamic Direction Score"], d["Dynamic Direction Score"])
                        self.assertEqual(s["Actual Selected"], s["Legacy Selected"])
                        if d["Ground Truth"] == "Trusted":
                            self.assertEqual(d["Dynamic Direction Classification"], "Trusted - Diagnostic Only")
                            self.assertIsNone(d["Dynamic Direction Correct"])
                    for row in rows(book["Pooled Evaluation"]):
                        ref = next(m for m in pooled["direction_evaluation"] if m["method"] == row["Evaluation Method"])
                        self.assertEqual(row["Valid Evaluation Count"], ref["valid_count"])
                        self.assertAlmostEqual(row["Accuracy"], (ref["tn"] + ref["tp"]) / ref["valid_count"])
                        if not n:
                            self.assertIsNone(row["Recall"])
                            self.assertIsNone(cutoffs[0]["Fake Detection Margin"])
                    for row in rows(book["Pooled Sensitivity"]):
                        self.assertEqual(row["Valid Evaluation Count"], 29)
                        self.assertEqual(row["Rounds With Minimum Spread Activated"], sum(
                            row["Minimum Spread"] is not None and r["dynamic_direction"]["raw_mad"] < row["Minimum Spread"]
                            for r in history.values()))
                finally:
                    book.close()
                before = writer.path.read_bytes()
                bad = deepcopy(history[1])
                bad["clients"]["client_0"]["dynamic_direction_score"] ^= 1
                with self.assertRaises(RuntimeError):
                    writer.save({1: bad})
                self.assertEqual(before, writer.path.read_bytes())

    def test_sensitivity_switch_does_not_affect_detection(self):
        cfg = settings(**{"direction-save-cutoff-analysis": False})
        record = synthetic_round(cfg)
        self.assertEqual(record["clients"], synthetic_round(settings())["clients"])
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            complete_direction_report(record, classes)
            self.assertNotIn("cutoff_sensitivity", record)
            writer = DefenseExcel(folder, meta)
            writer.save({1: record})
            book = load_workbook(writer.path, read_only=True)
            self.assertNotIn("Cutoff Sensitivity", book.sheetnames)
            book.close()

    def test_standalone_save_then_canonical_history_with_identical_cutoffs(self):
        cfg = settings()
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            first = synthetic_round(cfg)
            complete_direction_report(first, classes)
            second = deepcopy(first)
            second["round"] = 2
            DefenseExcel(folder, meta).save({1: first})
            DefenseExcel(folder, meta).save({2: second})
            # The reconstructed writer had only the XLSX precision for round 1.
            complete_direction_report(second, classes, first)
            writer = DefenseExcel(folder, meta)
            writer.save({1: first, 2: second})
            book = load_workbook(writer.path, read_only=True)
            try:
                cutoffs = rows(book["Dynamic Cutoff"])
                self.assertEqual(len(cutoffs), 2)
                self.assertEqual(cutoffs[1]["Cutoff Change from Previous Round"], 0)
            finally:
                book.close()
            second["cutoff_analysis"]["cutoff_change"] = 1e-5
            with self.assertRaisesRegex(RuntimeError, "Conflicting completed history"):
                writer.save({2: second})

    def test_read_only_clean_historical_workbook(self):
        root = Path(__file__).resolve().parents[1] / "results/tensorboard"
        path = next(root.glob("run_6339118711964220725_*/defense_scores.xlsx"), None)
        if path is None:
            self.skipTest("Original clean workbook unavailable")
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            directions = rows(book["Direction"])
        finally:
            book.close()
        expected = [(82.85052688523092, .13479319636635978, 84.35052688523092, 83.25490647433, 3),
                    (83.57200388532044, .05000628221040415, 85.07200388532044, 83.72202273195165, 3),
                    (83.08567326338533, .08199970103524379, 84.58567326338533, 83.33167236649106, 2)]
        for rnd, (median, mad, floored, raw, fps) in enumerate(expected, 1):
            sample = [d for d in directions if d["Round"] == rnd]
            heads = [d["Client ID"] for d in sample if d["Ground Truth"] == "Trusted"]
            data = {d["Client ID"]: {"median_angle": d["Median Angle (degrees)"], "valid": d["Direction Valid"],
                                     "valid_comparisons": d["Valid Comparison Count"],
                                     "angles_to_trusted": {h: d[f"Angle to {h} (degrees)"] for h in heads}}
                    for d in sample}
            benign = [d["Client ID"] for d in sample if d["Ground Truth"] == "Benign"]
            self.assertEqual(len(benign), 10)
            for floor, cutoff, false_positives in ((0., raw, fps), (.5, floored, 0)):
                stats, clients = detect_dynamic_direction(data, heads, multiplier=3., minimum_spread=floor)
                self.assertAlmostEqual(stats["trusted_median"], median, places=10)
                self.assertAlmostEqual(stats["raw_mad"], mad, places=10)
                self.assertAlmostEqual(stats["dynamic_cutoff"], cutoff, places=10)
                self.assertEqual(sum(clients[cid]["score"] == 0 for cid in benign), false_positives)


class DynamicFlowerTests(unittest.TestCase):
    def test_active_fedavg_and_tensorboard(self):
        from unittest.mock import patch
        from flwr.app import ArrayRecord
        from fl_defense.aggregation.logged_fedavg import LoggedFedAvg
        from fl_defense.detection.clustering import ClusteringConfig, ClusteringDefense
        from fl_defense.detection.combined import CombinedDefense
        from fl_defense.detection.validation import TrustedEvaluator
        from fl_defense.utils.tensorboard import ExperimentLogger
        from test_defense import tiny_model
        from test_defense_integration import ModelGrid
        from test_tensorboard import events
        try:
            from flwr.supercore.task_identity import TaskIdentity
        except ImportError:
            pass
        else:
            self.enterContext(patch.multiple(TaskIdentity, _run_id=99, _task_id=1, _node_id=0))

        class GridWithZeroUpdate(ModelGrid):
            def send_and_receive(self, messages, **kwargs):
                replies = super().send_and_receive(messages, **kwargs)
                for reply in replies:
                    if "arrays" in reply.content and reply.content["client-info"]["partition-id"] == 5:
                        reply.content["arrays"] = ArrayRecord(self.before[1])
                        self.expected[1]["client_5"] = self.before[1]
                return replies

        model = tiny_model()
        evaluator = TrustedEvaluator(model, np.array([[1, 0], [-1, 0]], np.float32),
                                     np.array([0, 1]), 2, "synthetic")
        for mode in ("shadow", "enforce"):
            # Isolate the direction component for this test only. Legacy passes
            # a zero update at 95°, whereas enforce must still exclude it.
            config = settings(mode, heads=3, **{
                "num-clients": 6, "num-server-rounds": 1, "attacks-enabled": False,
                "direction-min-spread-degrees": 60., "direction-threshold-degrees": 95.,
                "trust-weight-direction": 1., "trust-weight-clustering": 0.,
                "trust-weight-validation": 0., "trust-weight-magnitude": 0.,
            })
            grid = GridWithZeroUpdate(model, ids=range(6))
            with tempfile.TemporaryDirectory() as root, ExperimentLogger(root, 99, config, model.name) as logger:
                defense = ClusteringDefense(grid.schema, ClusteringConfig.from_config(config))
                combined = CombinedDefense(evaluator, DefenseConfig.from_config(config))
                strategy = LoggedFedAvg(logger, 6, clustering_defense=defense, combined_defense=combined)
                with patch.object(evaluator, "evaluate", wraps=evaluator.evaluate) as evaluate:
                    result = strategy.start(grid=grid, initial_arrays=ArrayRecord(model.get_weights()), num_rounds=1)
                    self.assertEqual(evaluate.call_count, 1)
                record = strategy.completed_defense_rounds[1]
                expected = [0, 1, 5] if mode == "shadow" else [0, 1, 2, 3, 4]
                self.assertEqual([i for i in grid.ids if record["clients"][f"client_{i}"]["selected"]], expected)
                for j, weight in enumerate(result.arrays.to_numpy_ndarrays()):
                    mean = np.average([grid.expected[1][f"client_{i}"][j] for i in expected],
                                      axis=0, weights=[i + 1 for i in expected])
                    np.testing.assert_allclose(weight, mean, atol=1e-6)
                directory = logger.run_dir / "defense"
                self.assertEqual(json.loads((directory / "round_001.json").read_text()), record)
                self.assertEqual(json.loads((directory / "direction_analysis.json").read_text()), pooled_report([record]))
                logger.flush()
                tags = events(logger.run_dir).Tags()["tensors"]
                prefix = "detection/dynamic_direction/"
                for key in ("trusted_median", "raw_mad", "minimum_spread_activated", "effective_spread",
                            "angular_margin", "dynamic_cutoff", "dynamic_direction/fpr", "legacy_direction/fpr",
                            "mad_within", "mad_between", "mad_pairwise", "combined_mad", "zero_spread",
                            "plots/mad_components", "plots/comparison_angular_margin", "plots/comparison_dynamic_cutoff",
                            "plots/methods_fpr", "plots/multiplier_fpr", "plots/cutoff", "plots/groups", "plots/clients", "plots/spread", "plots/extremes",
                            "plots/direction_confusion", "plots/combined_confusion", "plots/sensitivity_fpr"):
                    self.assertIn(prefix + key, tags)
                self.assertNotIn(prefix + "dynamic_direction/recall", tags)
