"""Deterministic geometry, reporting and workbook fixtures for the multi-head diagnostic."""

from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import load_workbook

from fl_defense.attacks.config import AttackConfig, assign_attacks
from fl_defense.data.client_identity import get_trusted_client_ids, trusted_ids_from_config
from fl_defense.detection.clustering import ClusteringConfig, ClusteringDefense
from fl_defense.detection.combined import CombinedDefense
from fl_defense.detection.defense_config import DefenseConfig, MULTI_HEAD, SINGLE_HEAD
from fl_defense.detection.direction import measure_multi_head_direction
from fl_defense.detection.parameters import Parameter, schema_json
from fl_defense.detection.vectors import model_vectors_with_angles
from fl_defense.utils.defense_excel import DefenseExcel, headers
from fl_defense.utils.direction_reporting import classify_clients, complete_direction_report, reporting_metadata
from fl_defense.utils.experiment_config import validate_experiment_config


SCHEMA = (Parameter("kernel", (2,), True), Parameter("moving_mean", (1,), False))


def config_for(heads=5, malicious=3):
    return {"num-clients": 15, "trusted-head-count": heads, "num-server-rounds": 3,
            "direction-measurement-mode": MULTI_HEAD, "clustering-enabled": True,
            "clustering-n-components": 2, "clustering-min-cluster-size": 2,
            "clustering-noise-distance-threshold": .5, "trust-threshold": .51,
            "attacks-enabled": True, "attacks-num-malicious": malicious,
            "attacks-enabled-types": '["label_flip","backdoor","model_replacement"]',
            "attacks-distribution": '{"label_flip":0.4,"backdoor":0.3,"model_replacement":0.3}'}


class SyntheticEvaluator:
    source = "Synthetic two-feature binary holdout"

    def evaluate(self, clients, head):
        inputs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]])
        labels = np.array([1, 0, 1, 0, 1, 0])
        results = {}
        for cid, (weights, _) in clients.items():
            logits = inputs @ weights[0]
            loss = np.logaddexp(0., logits) - labels * logits
            results[cid] = {"accuracy": float(np.mean((logits > 0) == labels)),
                            "loss": float(loss.mean()), "example_count": len(labels)}
        return results


def synthetic_round(config, rnd=1, zero_client=None):
    """Use actual detection and scoring code with synthetic models independent of assignments."""
    baseline = [np.array([.4, .1 * rnd], np.float32), np.zeros(1, np.float32)]
    clients = {}
    degrees = [0, 30, 32, 35, 38, 66, 47, 15, 81, 155, 40, 23, 75, 117, 5]
    for i, angle in reversed(list(enumerate(degrees))):
        radians = np.deg2rad(angle + (rnd - 1) * (i % 4 - 1))
        update = (.6 + .05 * i) * np.array([np.cos(radians), np.sin(radians)])
        cid = f"client_{i}"
        trained = baseline[0] if cid == zero_client else (baseline[0] + update).astype(np.float32)
        clients[cid] = ([trained, np.array([1000 * i], np.float32)], schema_json(SCHEMA))
    defense = ClusteringDefense(SCHEMA, ClusteringConfig.from_config(config))
    defense.begin_round(rnd, baseline)
    try:
        clusters, _ = defense.analyze(rnd, clients)
        combined = CombinedDefense(SyntheticEvaluator(), DefenseConfig.from_config(config))
        return combined.analyze(clients, clusters, defense.reference, SCHEMA, trusted_ids_from_config(config))
    finally:
        defense.release()


def synthetic_reporting(directory, config):
    trusted = trusted_ids_from_config(config)
    settings = AttackConfig.from_config(config)
    _, manifest = assign_attacks(config["num-clients"], settings, "client_0", trusted)
    path = Path(directory) / "attacks"
    path.mkdir()
    (path / "assignment_and_poisoning.json").write_text(json.dumps(manifest))
    classes = classify_clients(directory, config)
    metadata = {"Data Source": "SYNTHETIC TEST DATA — deterministic updates, simulated assignment labels",
                "Model": "Synthetic two-parameter classifier", "Validation-data source": SyntheticEvaluator.source,
                "Primary Reference Client": "client_0", "Trusted head ID": "client_0",
                "Trusted Head Count": len(trusted), "Trusted Head IDs": ", ".join(trusted),
                "Total Clients": config["num-clients"], **reporting_metadata(config, classes),
                **DefenseConfig.from_config(config).effective(), "Clustering settings": ClusteringConfig.from_config(config).effective(),
                "Effective attack settings": settings.effective()}
    return metadata, classes


class MultiHeadMeasurementTests(unittest.TestCase):
    def test_configuration(self):
        self.assertEqual(DefenseConfig.from_config({}).direction_measurement_mode, SINGLE_HEAD)
        validate_experiment_config(config_for())
        for change, reason in (({"direction-measurement-mode": "unknown"}, "direction-measurement-mode"),
                               ({"trusted-head-count": 1}, "at least two"),
                               ({"direction-reference": "unweighted_all_client_mean"}, "round_start_global"),
                               ({"fraction-train": .5}, "fraction-train"),
                               ({"trust-enabled": False}, "trust-enabled"),
                               ({"clustering-enabled": False}, "clustering-enabled")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                validate_experiment_config({**config_for(), **change})

    def test_geometry_order_symmetry_and_real_zero(self):
        vectors = {"client_10": [1, 1], "client_2": [-1, 0], "client_1": [0, 1],
                   "client_0": [1, 0], "client_4": [1, 0]}
        trusted = get_trusted_client_ids(11, 3)
        data = measure_multi_head_direction(vectors, trusted)
        self.assertEqual(list(data), ["client_0", "client_1", "client_2", "client_4", "client_10"])
        for cid in trusted:
            self.assertIsNone(data[cid]["angles_to_trusted"][cid])
            self.assertIsNone(data[cid]["cosine_to_trusted"][cid])
            self.assertEqual(data[cid]["valid_comparisons"], 2)
        for a, b in combinations(trusted, 2):
            for field in ("angles_to_trusted", "cosine_to_trusted", "dot_to_trusted"):
                self.assertEqual(data[a][field][b], data[b][field][a])
        self.assertEqual(data["client_0"]["median_angle"], 135.)
        self.assertEqual(data["client_4"]["minimum_angle"], 0.)
        self.assertEqual(data["client_4"]["valid_comparisons"], 3)
        np.testing.assert_allclose(list(data["client_10"]["angles_to_trusted"].values()), [45, 45, 135])
        np.testing.assert_allclose(list(data["client_4"]["angles_to_trusted"].values()), [0, 90, 180])

    def test_five_head_medians_and_population_standard_deviation(self):
        trusted = get_trusted_client_ids(15, 5)
        angles = np.deg2rad([0, 30, 32, 35, 38, 66])
        vectors = {f"client_{i}": np.array([np.cos(a), np.sin(a)]) for i, a in enumerate(angles)}
        data = measure_multi_head_direction(vectors, trusted)
        self.assertAlmostEqual(data["client_0"]["median_angle"], 33.5)
        self.assertAlmostEqual(data["client_5"]["median_angle"], 34.)
        self.assertAlmostEqual(data["client_0"]["std_angle"], np.std([30., 32., 35., 38.]))
        self.assertAlmostEqual(data["client_0"]["angular_range"], 8.)
        self.assertEqual(data["client_0"]["valid_comparisons"], 4)
        self.assertEqual(data["client_5"]["valid_comparisons"], 5)

    def test_invalid_updates_and_references(self):
        trusted = ("client_0", "client_1")
        vectors = {"client_0": [1., 0.], "client_1": [0., 1.]}
        for norm in (0., 1e-13, 1e-12):
            zero = [norm, 0.]
            row = measure_multi_head_direction({**vectors, "client_2": zero}, trusted)["client_2"]
            self.assertFalse(row["valid"])
            self.assertTrue(row["zero_or_near_zero"])
            self.assertIsNone(row["median_angle"])
            self.assertEqual(row["valid_comparisons"], 0)
            self.assertTrue(all(v is None for v in row["angles_to_trusted"].values()))
            self.assertTrue(row["invalid_reason"])
            with self.assertRaisesRegex(ValueError, "client_1"):
                measure_multi_head_direction({**vectors, "client_1": zero}, trusted)
        with self.assertRaisesRegex(ValueError, "client_1"):
            measure_multi_head_direction({"client_0": [1., 0.]}, trusted)
        for bad in ([1], [np.nan, 1], [1, np.inf], [[1, 2]]):
            with self.assertRaises(ValueError):
                measure_multi_head_direction({**vectors, "client_2": bad}, trusted)
        with self.assertRaisesRegex(ValueError, "client_3"):
            synthetic_round(config_for(), zero_client="client_3")

    def test_trainable_only_updates_and_schema_validation(self):
        start = [np.array([2, 3], np.float32), np.array([300], np.float32)]
        trained = [np.array([4, 5], np.float32), np.array([-300], np.float32)]
        clients = {"client_0": (trained, schema_json(SCHEMA)), "client_1": (trained, schema_json(SCHEMA))}
        residuals, updates, _ = model_vectors_with_angles(clients, start, SCHEMA, include_residuals=False)
        self.assertFalse(residuals)
        self.assertEqual(updates["client_0"].dtype, np.float64)
        np.testing.assert_array_equal(updates["client_0"], [2., 2.])
        np.testing.assert_array_equal(start[0], [2, 3])
        np.testing.assert_array_equal(trained[0], [4, 5])
        self.assertEqual(measure_multi_head_direction(updates, clients)["client_0"]["median_angle"], 0.)
        clients["client_1"] = (trained, schema_json(SCHEMA[::-1]))
        with self.assertRaisesRegex(ValueError, "schema mismatch for client_1"):
            model_vectors_with_angles(clients, start, SCHEMA, include_residuals=False)

    def test_same_selection_and_no_ground_truth_in_analysis(self):
        multi = synthetic_round(config_for())
        single = synthetic_round({**config_for(), "direction-measurement-mode": SINGLE_HEAD})
        different_assignment = synthetic_round(config_for(malicious=9))
        self.assertEqual(multi, different_assignment)
        for cid, client in multi["clients"].items():
            self.assertNotIn("ground_truth", client)
            self.assertNotIn("attack_type", client)
            self.assertEqual({k: v for k, v in client.items() if k != "multi_head_direction"}, single["clients"][cid])
            self.assertAlmostEqual(client["multi_head_direction"]["update_norm"], client["magnitude"]["norm"])
        self.assertAlmostEqual(multi["clients"]["client_0"]["multi_head_direction"]["median_angle"], 33.5, places=4)
        self.assertAlmostEqual(multi["trusted_pairs"][0]["dot_product"], .6 * .65 * np.cos(np.pi/6), places=6)


class MultiHeadWorkbookTests(unittest.TestCase):
    def test_thirty_round_pair_history(self):
        cfg = {**config_for(), "num-server-rounds": 30}
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            record = synthetic_round(cfg)
            complete_direction_report(record, classes)
            writer = DefenseExcel(folder, meta)
            writer.save({rnd: {**record, "round": rnd} for rnd in range(1, 31)})
            book = load_workbook(writer.path, read_only=True)
            try:
                self.assertEqual(book["Direction"].max_row - 1, 450)
                self.assertEqual(book["Direction Summary"].max_row - 1, 30)
                pairs = list(book["Trusted Pairs"].values)[1:]
                expected = [(rnd, a, b) for rnd in range(1, 31)
                            for a, b in combinations(trusted_ids_from_config(cfg), 2)]
                self.assertEqual([row[:3] for row in pairs], expected)
            finally:
                book.close()

    def test_dynamic_headers_and_assignment_scenarios(self):
        for heads, malicious in ((3, 0), (5, 0), (5, 3), (5, 5), (5, 7), (5, 9)):
            with self.subTest(heads=heads, malicious=malicious), tempfile.TemporaryDirectory() as folder:
                cfg = config_for(heads, malicious)
                meta, classes = synthetic_reporting(folder, cfg)
                record = synthetic_round(cfg)
                complete_direction_report(record, classes)
                json.dumps(record, allow_nan=False)
                writer = DefenseExcel(folder, meta)
                writer.save({1: record})
                writer.save({1: record})
                book = load_workbook(writer.path)
                try:
                    settings = dict(list(book["Configuration"].values)[1:])
                    self.assertEqual(settings["Fake Client Count"], malicious)
                    self.assertEqual(settings["Benign Regular Client Count"], 15 - heads - malicious)
                    self.assertEqual(settings["Total Benign Including Trusted"], 15 - malicious)
                    self.assertEqual(settings["Expected Total Unique Direction Comparisons"],
                                     heads * (heads - 1) // 2 + heads * (15 - heads))
                    self.assertEqual(book["Trusted Pairs"].max_row, 1 + heads * (heads-1)//2)
                    self.assertEqual(book["Direction Summary"].max_row, 2)
                    header, *rows = book["Direction"].values
                    self.assertEqual(list(header), headers("Direction", trusted_ids_from_config(cfg)))
                    self.assertEqual(sum(h.startswith("Angle to client_") for h in header), heads)
                    self.assertEqual(sum(h.startswith("Cosine Similarity to client_") for h in header), heads)
                    self.assertEqual([row[1] for row in rows], [f"client_{i}" for i in range(15)])
                    groups = {group: [] for group in ("Trusted", "Benign", "Fake")}
                    for values in rows:
                        row = dict(zip(header, values, strict=True))
                        cid = row["Client ID"]
                        self.assertEqual(row["Ground Truth"], classes[cid]["ground_truth"])
                        self.assertEqual(row["Attack Type"], classes[cid]["attack_type"] or "None")
                        self.assertEqual(row["Multi-Head Decision Status"], "Not evaluated")
                        groups[row["Ground Truth"]].append(row["Median Angle (degrees)"])
                        if row["Ground Truth"] == "Trusted":
                            self.assertIsNone(row[f"Angle to {cid} (degrees)"])
                            self.assertIsNone(row[f"Cosine Similarity to {cid}"])
                    fields, values = book["Direction Summary"].values
                    summary = dict(zip(fields, values, strict=True))
                    for group, medians in groups.items():
                        if medians:
                            self.assertAlmostEqual(summary[f"{group} Median of Median Angles"], np.median(medians))
                            self.assertAlmostEqual(summary[f"{group} Std of Median Angles"], np.std(medians))
                    if not malicious:
                        self.assertEqual(settings["Fake Client IDs"], "None")
                        self.assertIsNone(summary["Fake Mean of Median Angles"])
                        self.assertIsNone(summary["Mean Fake Minus Mean Benign Angle"])
                    else:
                        self.assertAlmostEqual(summary["Mean Fake Minus Mean Benign Angle"],
                                               np.mean(groups["Fake"]) - np.mean(groups["Benign"]))
                finally:
                    book.close()

    def test_invalid_regular_and_history_checks(self):
        cfg = config_for()
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            first = synthetic_round(cfg, zero_client="client_10")
            second = synthetic_round(cfg, 2)
            for record in (first, second):
                complete_direction_report(record, classes)
            self.assertEqual(first["direction_summary"]["invalid_count"], 1)
            writer = DefenseExcel(folder, meta)
            writer.save({1: first})
            DefenseExcel(folder, meta).save({2: second})
            book = load_workbook(writer.path)
            try:
                self.assertEqual(book["Trusted Pairs"].max_row, 21)
                self.assertEqual(book["Direction Summary"].max_row, 3)
                fields, *rows = book["Direction"].values
                row = dict(zip(fields, rows[10], strict=True))
                self.assertIsNone(row["Median Angle (degrees)"])
                self.assertIsNone(row["Angle to client_0 (degrees)"])
                self.assertFalse(row["Direction Valid"])
                self.assertTrue(row["Invalid Reason"])
            finally:
                book.close()
            original = writer.path.read_bytes()
            for error in ("duplicate", "reversed", "missing", "conflict", "summary"):
                bad = deepcopy(second)
                pairs = bad["trusted_pairs"]
                if error == "duplicate":
                    pairs.append(pairs[0])
                elif error == "reversed":
                    pairs[0]["client_a"], pairs[0]["client_b"] = pairs[0]["client_b"], pairs[0]["client_a"]
                elif error == "missing":
                    pairs.pop()
                elif error == "conflict":
                    pairs[0]["dot_product"] += 1
                else:
                    bad["direction_summary"]["valid_count"] += 1
                with self.assertRaises(RuntimeError):
                    writer.save({2: bad})
                self.assertEqual(writer.path.read_bytes(), original)


class PhaseTwoReportingTests(unittest.TestCase):
    def test_one_head_still_uses_legacy_scoring(self):
        cfg = {**config_for(heads=1), "direction-measurement-mode": SINGLE_HEAD}
        validate_experiment_config(cfg)
        record = synthetic_round(cfg)
        self.assertNotIn("trusted_pairs", record)
        self.assertNotIn("multi_head_direction", record["clients"]["client_0"])
        self.assertEqual(record["clients"]["client_0"]["direction"]["angle"], 0.)
        self.assertEqual(record["clients"]["client_9"]["direction"]["score"], 0)

    def test_aligned_updates_extremes_and_ties(self):
        rows = measure_multi_head_direction({
            "client_0": [1, 1], "client_1": [2, 2], "client_2": [-1, 1],
            "client_10": [4, 4], "client_11": [0, 0], "client_12": [1, 1.000001],
        }, ("client_2", "client_1", "client_0"))
        self.assertEqual(rows["client_0"]["nearest_trusted_client_id"], "client_1")
        self.assertEqual(rows["client_10"]["median_angle"], 0.)
        self.assertEqual(rows["client_10"]["nearest_trusted_client_id"], "client_0")
        self.assertEqual(rows["client_10"]["farthest_trusted_client_id"], "client_2")
        self.assertIsNone(rows["client_11"]["nearest_trusted_client_id"])
        self.assertIsNone(rows["client_11"]["farthest_trusted_client_id"])
        self.assertGreater(rows["client_12"]["minimum_angle"], 0)

    def test_manifest_classification_and_zero_denominator(self):
        cfg = config_for(heads=2)
        with tempfile.TemporaryDirectory() as folder:
            synthetic_reporting(folder, cfg)
            manifest = Path(folder) / "attacks" / "assignment_and_poisoning.json"
            data = json.loads(manifest.read_text())
            data["assignments"] = {"client_2": "model_replacement", "client_4": "backdoor", "client_7": "label_flip"}
            manifest.write_text(json.dumps(data))
            classes = classify_clients(folder, cfg)
            self.assertEqual({cid: row["attack_type"] for cid, row in classes.items()
                              if row["ground_truth"] == "Fake"}, data["assignments"])
            meta = reporting_metadata(cfg, classes)
            self.assertEqual(meta["Model Replacement Client IDs"], "client_2")
            record = synthetic_round(cfg)
            complete_direction_report(record, classes)
            summary = record["direction_summary"]
            self.assertEqual(summary["groups"]["Trusted"]["std_angle"], 0.)
            for group in ("fake", "benign"):
                self.assertIsNone(summary[group + "_std_ratio"])
                self.assertIs(summary[group + "_std_ratio_valid"], False)
            writer = DefenseExcel(folder, meta)
            writer.save({1: record})
            writer.save({1: record})
            book = load_workbook(writer.path)
            try:
                header, row = book["Direction Summary"].values
                self.assertIsNone(row[header.index("Fake Standard Deviation / Trusted Standard Deviation")])
                self.assertIs(row[header.index("Fake Standard Deviation Ratio Valid")], False)
            finally:
                book.close()

    def test_client_history_missing_and_invalid_replies(self):
        cfg = config_for(malicious=0)
        with tempfile.TemporaryDirectory() as folder:
            meta, classes = synthetic_reporting(folder, cfg)
            for rnd in (1, 2):
                record = synthetic_round(cfg, rnd, zero_client="client_10")
                del record["clients"]["client_14"]
                if rnd == 2:
                    del record["clients"]["client_11"]
                complete_direction_report(record, classes)
                DefenseExcel(folder, meta).save({rnd: record})
            book = load_workbook(Path(folder) / "defense_scores.xlsx")
            try:
                header, *rows = book["Client Direction Summary"].values
                invalid, partial, absent = [dict(zip(header, rows[i], strict=True)) for i in (10, 11, 14)]
                self.assertEqual(invalid["Invalid Direction Rounds"], 2)
                self.assertEqual(invalid["Valid Direction Rounds"], 0)
                self.assertIsNone(invalid["Mean Signed Deviation from Trusted Median"])
                self.assertIsNone(invalid["Standard Deviation Across Rounds"])
                self.assertEqual(partial["Participating Rounds"], 1)
                self.assertEqual(partial["Standard Deviation Across Rounds"], 0.)
                self.assertEqual(absent["Participating Rounds"], 0)
                self.assertIsNone(absent["Selection Percentage"])
                self.assertEqual(absent["Total Rejected Rounds"], 0)
            finally:
                book.close()

    def test_three_round_snapshots_and_comparisons(self):
        for malicious in (0, 3):
            with self.subTest(malicious=malicious), tempfile.TemporaryDirectory() as folder:
                cfg = config_for(malicious=malicious)
                meta, classes = synthetic_reporting(folder, cfg)
                writer = DefenseExcel(folder, meta)
                history = {}
                for rnd in (1, 2, 3):
                    record = synthetic_round(cfg, rnd)
                    complete_direction_report(record, classes)
                    history[rnd] = record
                    writer.save(history)
                    by_group = {g: [c["multi_head_direction"]["median_angle"] for c in record["clients"].values()
                                    if c["ground_truth"] == g] for g in ("Trusted", "Benign", "Fake")}
                    trusted, benign, fake = by_group.values()
                    summary = record["direction_summary"]
                    reference = np.median(trusted)
                    for client in record["clients"].values():
                        row = client["multi_head_direction"]
                        delta = row["median_angle"] - reference
                        self.assertEqual(row["trusted_group_median"], reference)
                        self.assertEqual(row["signed_deviation"], delta)
                        self.assertEqual(row["absolute_deviation"], abs(delta))
                    self.assertAlmostEqual(summary["benign_std_ratio"], np.std(benign) / np.std(trusted))
                    self.assertTrue(summary["benign_std_ratio_valid"])
                    self.assertAlmostEqual(summary["maximum_benign_minus_trusted_median"], max(benign) - reference)
                    self.assertAlmostEqual(summary["absolute_benign_minus_trusted_median_angle"],
                                           abs(np.median(benign) - reference))
                    if malicious:
                        self.assertAlmostEqual(summary["fake_minus_benign_median_angle"], np.median(fake) - np.median(benign))
                        self.assertAlmostEqual(summary["minimum_fake_minus_trusted_median"], min(fake) - reference)
                        self.assertAlmostEqual(summary["separation_gap"], min(fake) - max(benign))
                        self.assertAlmostEqual(summary["fake_std_ratio"], np.std(fake) / np.std(trusted))
                    else:
                        self.assertIsNone(summary["separation_gap"])
                        self.assertIsNone(summary["fake_std_ratio_valid"])
                        self.assertTrue(all(v is None for v in summary["groups"]["Fake"].values()))
                DefenseExcel(folder, meta).save(history)
                book = load_workbook(writer.path)
                try:
                    group_sheet = book["Direction Summary"]
                    group_header = [cell.value for cell in group_sheet[1]]
                    gap_cell = group_sheet[2][group_header.index("Separation Gap")]
                    self.assertIn("°", gap_cell.number_format)
                    self.assertEqual(gap_cell.value is None, malicious == 0)
                    for pair in list(book["Trusted Pairs"].values)[1:]:
                        rnd, a, b, norm_a, norm_b, dot, cosine, angle, valid, reason = pair
                        self.assertTrue(valid)
                        self.assertIsNone(reason)
                        self.assertAlmostEqual(dot / (norm_a * norm_b), cosine)
                        self.assertAlmostEqual(np.cos(np.radians(angle)), cosine)
                        for cid, head in ((a, b), (b, a)):
                            data = history[rnd]["clients"][cid]["multi_head_direction"]
                            self.assertAlmostEqual(angle, data["angles_to_trusted"][head])
                    for page in book:
                        self.assertTrue(page.freeze_panes and page.auto_filter.ref)
                        if page.title == "Configuration":
                            continue
                        expected = {"Trusted Pairs": 30, "Direction Summary": 3, "Client Direction Summary": 15}
                        self.assertEqual(page.max_row - 1, expected.get(page.title, 45))
                        if page.title not in expected:
                            for rnd, cid, role, group, attack, *_ in list(page.values)[1:]:
                                self.assertEqual(group, classes[cid]["ground_truth"])
                                self.assertEqual(attack, classes[cid]["attack_type"] or "None")
                                self.assertEqual(role, "trusted_head" if group == "Trusted" else "client")
                    header, *rows = book["Client Direction Summary"].values
                    self.assertEqual([row[0] for row in rows], list(classes))
                    for values in rows:
                        row = dict(zip(header, values, strict=True))
                        clients = [record["clients"][row["Client ID"]] for record in history.values()]
                        medians = [c["multi_head_direction"]["median_angle"] for c in clients]
                        deltas = np.array([c["multi_head_direction"]["signed_deviation"] for c in clients])
                        self.assertEqual(row["Participating Rounds"], 3)
                        self.assertAlmostEqual(row["Median of Median Angles Across Rounds"], np.median(medians))
                        self.assertAlmostEqual(row["Standard Deviation Across Rounds"], np.std(medians))
                        self.assertAlmostEqual(row["Mean Signed Deviation from Trusted Median"], deltas.mean())
                        self.assertAlmostEqual(row["Mean Absolute Deviation from Trusted Median"], np.abs(deltas).mean())
                        self.assertAlmostEqual(row["Maximum Absolute Deviation from Trusted Median"], np.abs(deltas).max())
                        self.assertEqual(row["Number of Rounds Above Trusted Median"], sum(deltas > 0))
                        self.assertEqual(row["Number of Rounds Below Trusted Median"], sum(deltas < 0))
                        selected = sum(c["selected"] for c in clients)
                        self.assertAlmostEqual(row["Selection Percentage"], selected / 3)
                        self.assertEqual(row["Total Selected Rounds"], selected)
                        self.assertEqual(row["Total Rejected Rounds"], 3 - selected)
                        for name in ("Legacy Direction", "Clustering", "Magnitude", "Validation"):
                            component = name.split()[-1].lower()
                            self.assertEqual(row[name + " Failures"], sum(c[component]["score"] == 0 for c in clients))
                finally:
                    book.close()
