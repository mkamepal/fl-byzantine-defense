"""Phase 3.1 tests with scalar, synthetic model and read-only workbook fixtures."""

from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import unittest

from openpyxl import load_workbook

from analyze_direction_methods import analyze, replay_workbook
from fl_defense.detection.defense_config import BASELINE, COMBINED, PAIRWISE, WITHIN, DefenseConfig
from fl_defense.detection.dynamic_direction import (
    calculate_trusted_direction_statistics, detect_direction_methods, method_cutoff, score_dynamic_direction,
)
from fl_defense.utils.defense_excel import DefenseExcel
from fl_defense.utils.direction_evaluation import SWEEP, pooled_report
from fl_defense.utils.direction_reporting import complete_direction_report
from test_dynamic_direction import rows, settings
from test_multi_head_direction import synthetic_reporting, synthetic_round


def fixture(count, angles):
    ids = [f"client_{i}" for i in range(count)]
    matrix = {cid: {cid: None} for cid in ids}
    for (a, b), value in zip(combinations(ids, 2), angles, strict=True):
        matrix[a][b] = matrix[b][a] = value
    return {cid: {"valid": True, "valid_comparisons": count - 1, "angles_to_trusted": row,
                  "median_angle": median(x for x in row.values() if x is not None)}
            for cid, row in matrix.items()}


def config(method=COMBINED, mode="shadow", **params):
    return settings(mode, **{"direction-cutoff-method": method, **params})


class CombinedMadTests(unittest.TestCase):
    def test_unique_angles_and_within_mad(self):
        angles = [83.9, 84.1, 84.5, 84.7, 82., 84., 83., 82., 85., 80.]
        data = fixture(5, angles)
        stats = calculate_trusted_direction_statistics(data, list(reversed(data)))
        self.assertAlmostEqual(stats["individual_within_mad"]["client_0"], .3)
        self.assertIsNone(stats["within_deviations"]["client_1"]["client_1"])
        self.assertEqual(stats["pair_count"], 10)
        self.assertEqual(stats["pairwise_median"], median(angles))
        self.assertEqual(stats["mad_pairwise"], median(abs(x - median(angles)) for x in angles))
        within = []
        for cid, row in data.items():
            values = [x for x in row["angles_to_trusted"].values() if x is not None]
            within.append(median(abs(x - median(values)) for x in values))
            self.assertEqual(within[-1], stats["individual_within_mad"][cid])
        self.assertEqual(stats["mad_within"], median(within))
        self.assertAlmostEqual(stats["combined_mad"], math.hypot(stats["mad_between"], median(within)))
        data["client_1"]["angles_to_trusted"]["client_0"] += 1
        with self.assertRaisesRegex(ValueError, "Asymmetric"):
            calculate_trusted_direction_statistics(data, list(data))

    def test_zero_components_and_boundary(self):
        for n, angles, between, within in [(3, [80, 80, 82], 0, 1), (5, [80]*6 + [85]*4, 2.5, 0),
                                           (3, [80]*3, 0, 0)]:
            data = fixture(n, angles)
            stats = calculate_trusted_direction_statistics(data, list(data))
            self.assertEqual((stats["mad_between"], stats["mad_within"]), (between, within))
            point = method_cutoff(stats, COMBINED, 4.2, 180.)
            spread = math.hypot(between, within)
            cutoff = stats["trusted_median"] + 4.2*spread
            self.assertEqual(point["dynamic_cutoff"], cutoff)
            self.assertEqual(point["zero_spread"], not spread)
            for angle, passed in [(70., 1), (cutoff, 1), (math.nextafter(cutoff, 180.), 0)]:
                row = score_dynamic_direction({"valid": True, "median_angle": angle}, point)
                self.assertEqual(row["score"], passed)
                self.assertEqual(row["normalized_deviation"],
                                 (angle - stats["trusted_median"]) / spread if spread else None)
        with self.assertLogs("flwr", "WARNING") as log:
            stats, methods = detect_direction_methods(data, list(data), COMBINED, DefenseConfig().multipliers, .5)
        self.assertTrue(any("No trusted variability" in line for line in log.output))
        self.assertEqual(stats["dynamic_cutoff"], 80)
        self.assertEqual(stats["methods"][BASELINE]["dynamic_cutoff"], 81.5)
        json.dumps([stats, methods], allow_nan=False)

    def test_independent_multipliers_and_validation(self):
        for name in ("pairwise", "within", "combined"):
            key = "direction-" + name + "-mad-multiplier"
            for invalid in (True, False, "4", 0, -1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    DefenseConfig.from_config(config(**{key: invalid}))
        cfg = config(**{"direction-pairwise-mad-multiplier": 1., "direction-within-mad-multiplier": 2.,
                        "direction-combined-mad-multiplier": 6., "direction-min-spread-degrees": 20.})
        stats = synthetic_round(cfg)["dynamic_direction"]
        for method, field, k in [(PAIRWISE, "mad_pairwise", 1), (WITHIN, "mad_within", 2),
                                 (COMBINED, "combined_mad", 6)]:
            self.assertEqual(stats["methods"][method]["angular_margin"], k * stats[field])
            self.assertIsNone(stats["methods"][method]["minimum_spread"])
        self.assertEqual(stats["methods"][BASELINE]["angular_margin"], 60.)
        self.assertEqual(stats["multiplier"], 6.)

    def test_isolation_and_mode_selection(self):
        legacy = synthetic_round(settings("legacy"))
        baseline = synthetic_round(settings())
        self.assertEqual(baseline, synthetic_round(config(BASELINE)))
        for method in (BASELINE, PAIRWISE, WITHIN, COMBINED):
            shadow = synthetic_round(config(method))
            enforce = synthetic_round(config(method, "enforce"))
            for cid, c in shadow["clients"].items():
                actual = enforce["clients"][cid]
                self.assertEqual(c["selected"], legacy["clients"][cid]["selected"])
                self.assertEqual(c["direction_methods"][BASELINE]["score"],
                                 baseline["clients"][cid]["dynamic_direction_score"])
                self.assertEqual(actual["direction_methods"], c["direction_methods"])
                expected = c["direction_methods"][method]
                trust = (sum(c[k]["score"] for k in ("clustering", "magnitude", "validation")) + expected["score"])/4
                self.assertEqual(actual["direction"]["score"], expected["score"])
                self.assertEqual(actual["trust_score"], trust)
                self.assertEqual(actual["selected"], trust >= .51)
        with tempfile.TemporaryDirectory() as folder:
            _, classes = synthetic_reporting(folder, config())
            other = deepcopy(shadow)
            for cid, group in classes.items():
                if group["ground_truth"] != "Trusted":
                    group.update(ground_truth="Fake", attack_type="label_flip")
            complete_direction_report(other, classes)
            self.assertEqual(other["dynamic_direction"], shadow["dynamic_direction"])
            for cid, client in other["clients"].items():
                self.assertEqual(client["direction_methods"], shadow["clients"][cid]["direction_methods"])
        data = {cid: c["multi_head_direction"] for cid, c in shadow["clients"].items()}
        heads = shadow["trusted_client_ids"]
        for cid in set(data) - set(heads):
            data[cid].update(median_angle=180., angles_to_trusted=dict.fromkeys(heads, 180.))
        stats, _ = detect_direction_methods(data, heads, COMBINED, DefenseConfig().multipliers, .5)
        self.assertEqual(stats["methods"], shadow["dynamic_direction"]["methods"])

    def test_invalid_and_sensitivity(self):
        cfg = config(mode="enforce", **{"trust-threshold": 0.})
        with tempfile.TemporaryDirectory() as folder:
            _, classes = synthetic_reporting(folder, cfg)
            record = synthetic_round(cfg, zero_client="client_10")
            complete_direction_report(record, classes)
        client = record["clients"]["client_10"]
        for outcome in client["direction_methods"].values():
            self.assertIsNone(outcome["score"])
            self.assertIsNone(outcome["trust_score"])
            self.assertFalse(outcome["selected"])
        self.assertFalse(client["selected"])
        self.assertEqual(len(SWEEP), 71)
        self.assertTrue({1, 3, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 5, 6, 8} <= set(SWEEP))
        points = record["cutoff_sensitivity"]
        self.assertEqual(len(points), 72 + 3*71)
        valid_benign = sum(c["ground_truth"] == "Benign" and c["dynamic_eligible"]
                           for c in record["clients"].values())
        for p in points:
            self.assertEqual(p["invalid_count"], 1)
            self.assertEqual(p["combined_tn"], valid_benign)
            self.assertEqual(p["combined_invalid_count"], 1)
            self.assertEqual(p["combined_fp"], 0)
            if p["cutoff_method"] != BASELINE:
                self.assertIsNone(p["minimum_spread"])
                self.assertEqual(p["activated_rounds"], 0)
            if p["cutoff_method"] == COMBINED and p["multiplier"] == 4.2:
                self.assertEqual(p["dynamic_cutoff"], record["dynamic_direction"]["dynamic_cutoff"])
                self.assertEqual(p["fp"], record["direction_evaluation"]["dynamic_direction"]["fp"])
        json.dumps(record, allow_nan=False)

    def test_excel_replay_and_history(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            history = {}
            for r in range(1, 4):
                record = synthetic_round(cfg, rnd=r)
                complete_direction_report(record, classes, history.get(r-1))
                history[r] = record
            writer = DefenseExcel(folder, meta)
            writer.save(history)
            writer.save(history)
            book = load_workbook(writer.path, read_only=True)
            try:
                for name, n in (("Within MAD", 15), ("Dynamic Cutoff", 3), ("Direction Evaluation", 33),
                                ("Pooled Evaluation", 11), ("Cutoff Sensitivity", 855), ("Pooled Sensitivity", 285)):
                    self.assertEqual(book[name].max_row - 1, n)
                for row in rows(book["Within MAD"]):
                    cid = row["Trusted Client ID"]
                    self.assertIsNone(row["Angle to " + cid])
                    self.assertIsNone(row["Absolute Deviation to " + cid])
                    dev = [v for k, v in row.items() if k.startswith("Absolute Deviation to") and v is not None]
                    self.assertAlmostEqual(median(dev), row["Individual Within-Client MAD"])
                for row in rows(book["Direction"]):
                    self.assertEqual(row["Combined MAD Direction Score"], row["Dynamic Direction Score"])
                for row in rows(book["Scores"]):
                    self.assertEqual(row["Combined MAD Classification"], row["Dynamic Combined Classification"])
                    self.assertEqual(row["Combined MAD Trust Score"], row["Dynamic Trust Score"])
                point = next(p for p in rows(book["Pooled Sensitivity"]) if p["Cutoff Method"] == COMBINED
                             and p["MAD Multiplier"] == 4.2)
                margins = [r["dynamic_direction"]["angular_margin"] for r in history.values()]
                self.assertAlmostEqual(point["Mean Angular Margin"], sum(margins)/3)
                self.assertEqual(point["Combined True Positives"], sum(
                    r["direction_evaluation"]["dynamic_combined"]["tp"] for r in history.values()))
            finally:
                book.close()
            with self.assertRaises(FileExistsError):
                analyze([writer.path], writer.path)
            _, replay = replay_workbook(writer.path)
            for record in replay:
                self.assertEqual(record["direction_evaluation"], history[record["round"]]["direction_evaluation"])
            broken = load_workbook(writer.path)
            broken["Trusted Pairs"].delete_rows(2)
            missing = Path(folder)/"missing.xlsx"
            broken.save(missing)
            broken.close()
            with self.assertRaisesRegex(ValueError, "pairwise"):
                replay_workbook(missing)

    def test_original_clean_and_attacked_workbooks(self):
        root = Path(__file__).resolve().parents[1]/"results"/"tensorboard"
        for run, count, expected, totals in (
            ("6339118711964220725", 0, [(82.850527,.134793,.33737,.363305,84.376409),
                (83.572004,.050006,.11599,.126308,84.102498), (83.085673,.082000,.15710,.177211,83.829959)],
             (0,30,0,0)),
            ("5377740486562678343", 3, [(84.350779,.146032,.201321,.248707,85.395349),
                (85.801389,.091838,.08809,.127257,86.335870), (84.547720,.138854,.14226,.198791,85.382644)],
             (9,21,0,0))):
            with self.subTest(run=run):
                path = next(root.glob(f"run_{run}_*/defense_scores.xlsx"), None)
                if not path:
                    self.skipTest("Local historical workbook unavailable")
                info, records = replay_workbook(path, 4.2)
                self.assertEqual(info["Fake Client Count"], count)
                for r, values in zip(records, expected, strict=True):
                    for field, ref in zip(("trusted_median", "mad_between", "mad_within", "combined_mad",
                                           "dynamic_cutoff"), values, strict=True):
                        self.assertAlmostEqual(r["dynamic_direction"][field], ref, delta=5.1e-6)
                metrics = next(row for row in pooled_report(records)["direction_evaluation"]
                               if row["method"] == "Combined MAD Direction")
                self.assertEqual(tuple(metrics[k] for k in ("tp","tn","fp","fn")), totals)
