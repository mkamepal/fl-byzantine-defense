"""Atomic snapshots of already-computed defense results, owned by the server.

No scoring is performed here. Existing workbook rows are merged by round/client
and conflicting history is rejected, even if a writer is reconstructed.
"""

from collections import Counter
from itertools import combinations
import json
import logging
import math
import os
from pathlib import Path
import tempfile

from filelock import FileLock
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from fl_defense.attacks.config import ATTACK_NAMES
from fl_defense.data.client_identity import client_role, get_trusted_client_ids
from fl_defense.detection.defense_config import DIRECTION_REFERENCES, MULTI_HEAD, ROUND_START_GLOBAL, SINGLE_HEAD
from fl_defense.detection.parameters import client_number
from fl_defense.utils.direction_reporting import GROUPS, classify_clients, reporting_metadata


# Header -> path in the canonical client result. Round/client/head are added by
# the exporter; measurements and decisions are copied, never recalculated.
COLUMNS = {
    "Scores": [("Clustering Score", "clustering.score"), ("Direction Score", "direction.score"),
               ("Magnitude Score", "magnitude.score"), ("Validation Score", "validation.score"),
               ("Trust Score", "trust_score"), ("Selected", "selected")],
    "Direction": [("Head Client ID", "head_client"), ("Direction Vector Baseline", "direction_reference"),
                  ("Cosine Similarity to Head Direction Vector", "direction.cosine_similarity"),
                  ("Angle Between Round-Start Global Weights and Submitted Client Weights (degrees)",
                   "direction.model_to_global_angle"),
                  ("Scoring Angle to Head Direction Vector (degrees)", "direction.angle"),
                  ("Direction Threshold (degrees)", "direction.threshold_degrees"),
                  ("Client Direction Vector L2 Norm", "direction.vector_norm"),
                  ("Head Direction Vector L2 Norm", "direction.head_vector_norm"),
                  ("Client Zero Direction Vector", "direction.zero_vector"),
                  ("Head Zero Direction Vector", "direction.head_zero_vector"), ("Direction Score", "direction.score")],
    "Magnitude": [("Update L2 Norm", "magnitude.norm"), ("Head Update L2 Norm", "magnitude.head_norm"),
                  ("Relative Tolerance", "magnitude.threshold"), ("Lower Bound", "magnitude.lower_bound"),
                  ("Upper Bound", "magnitude.upper_bound"), ("Magnitude Score", "magnitude.score")],
    "Validation": [("Validation Loss", "validation.loss"), ("Validation Accuracy", "validation.accuracy"),
                   ("Validation Example Count", "validation.example_count"),
                   ("Head Validation Accuracy", "validation.head_accuracy"),
                   ("Accuracy Tolerance", "validation.accuracy_tolerance"),
                   ("Minimum Accepted Accuracy", "validation.minimum_accuracy"), ("Validation Score", "validation.score")],
    "Clustering": [("Cluster Label", "clustering.label"), ("Membership Strength", "clustering.membership_strength"),
                   ("PCA Coordinates (JSON)", "clustering.pca_coordinates"),
                   ("PCA Distance to Head", "clustering.head_distance"),
                   ("Noise Distance Threshold", "clustering.noise_distance_threshold"), ("Clustering Score", "clustering.score")],
}


def attack_metadata(run_dir, config):
    return reporting_metadata(config, classify_clients(run_dir, config))


PAIR_COLUMNS = [
    ("Round", "round"), ("Trusted Client A", "client_a"), ("Trusted Client B", "client_b"),
    ("Client A Update Norm", "norm_a"), ("Client B Update Norm", "norm_b"),
    ("Dot Product", "dot_product"), ("Cosine Similarity", "cosine_similarity"),
    ("Angle (degrees)", "angle"), ("Valid Comparison", "valid"), ("Invalid Reason", "invalid_reason"),
]
SUMMARY_COLUMNS = [
    ("Round", "round"), ("Total Participating Clients", "total"),
    ("Trusted Client Count", "counts.Trusted"), ("Benign Regular Client Count", "counts.Benign"),
    ("Fake Client Count", "counts.Fake"), ("Valid Direction Count", "valid_count"),
    ("Invalid Direction Count", "invalid_count"),
] + [(f"{group} {label}", f"groups.{group}.{field}") for group in GROUPS for label, field in (
    ("Minimum Median Angle", "minimum_angle"), ("Maximum Median Angle", "maximum_angle"),
    ("Mean of Median Angles", "mean_angle"), ("Median of Median Angles", "median_angle"),
    ("Std of Median Angles", "std_angle"),
)] + [
    ("Mean Fake Minus Mean Benign Angle", "fake_minus_benign_mean_angle"),
    ("Median Fake Minus Median Benign Angle", "fake_minus_benign_median_angle"),
]
STAT_FIELDS = ("minimum_angle", "maximum_angle", "mean_angle", "median_angle", "std_angle", "angular_range")
MULTI = "multi_head_direction."
KEY_FIELDS = {"Trusted Pairs": ("round", "client_a", "client_b"), "Direction Summary": ("round",)}
CLASSIFICATION = [("Ground Truth", "ground_truth"), ("Attack Type", "attack_type")]
COLORS = {"Trusted": "DCEEFF", "Benign": "DCF3E2", "Fake": "FADBD8"}


def workbook_columns(trusted=()):
    identity = [("Round", "round"), ("Client ID", "client_id")]
    role = ("Client Role", "role")
    if not trusted:
        return {name: identity + fields + CLASSIFICATION + [role] for name, fields in COLUMNS.items()}
    prefix = identity + [role] + CLASSIFICATION
    sheets = {name: prefix + fields for name, fields in COLUMNS.items()}
    sheets["Scores"].append(("Multi-Head Median Angle (degrees)", MULTI + "median_angle"))
    sheets["Direction"] = prefix + [
        ("Direction Vector Reference", "direction_reference"),
        ("Client Update L2 Norm", MULTI + "update_norm"),
        ("Model-to-Global Angle (degrees)", "direction.model_to_global_angle"),
    ] + [(f"Angle to {cid} (degrees)", MULTI + "angles_to_trusted." + cid) for cid in trusted] + [
        (f"Cosine Similarity to {cid}", MULTI + "cosine_to_trusted." + cid) for cid in trusted
    ] + [
        ("Valid Comparison Count", MULTI + "valid_comparisons"),
        ("Minimum Angle (degrees)", MULTI + "minimum_angle"),
        ("Maximum Angle (degrees)", MULTI + "maximum_angle"),
        ("Mean Angle (degrees)", MULTI + "mean_angle"),
        ("Median Angle (degrees)", MULTI + "median_angle"),
        ("Standard Deviation (degrees)", MULTI + "std_angle"),
        ("Angular Range (degrees)", MULTI + "angular_range"),
        ("Zero or Near-Zero Update", MULTI + "zero_or_near_zero"),
        ("Direction Valid", MULTI + "valid"), ("Invalid Reason", MULTI + "invalid_reason"),
        ("Legacy Head Client ID", "head_client"),
        ("Legacy Scoring Angle (degrees)", "direction.angle"),
        ("Legacy Direction Threshold (degrees)", "direction.threshold_degrees"),
        ("Legacy Direction Score", "direction.score"),
        ("Multi-Head Decision Status", MULTI + "decision_status"),
        ("Legacy Cosine Similarity to Head", "direction.cosine_similarity"),
        ("Head Direction Vector L2 Norm", "direction.head_vector_norm"),
        ("Client Zero Direction Vector", "direction.zero_vector"),
        ("Head Zero Direction Vector", "direction.head_zero_vector"),
    ]
    sheets["Trusted Pairs"] = PAIR_COLUMNS
    sheets["Direction Summary"] = SUMMARY_COLUMNS
    return sheets


def headers(sheet, trusted=()):
    return [name for name, _ in workbook_columns(trusted)[sheet]]


def _row(columns, record):
    values = []
    for _, path in columns:
        value = record
        for key in path.split("."):
            value = value[key]
        if path == "clustering.pca_coordinates":
            value = json.dumps(value, allow_nan=False)
        values.append(value)
    return tuple(values)


def _key(sheet, fields):
    return tuple(fields[name] for name in KEY_FIELDS.get(sheet, ("round", "client_id")))


def _fields(columns, row):
    return {path: value for (_, path), value in zip(columns, row, strict=True)}


def _insert(table, sheet, columns, record):
    row = _row(columns, record)
    key = _key(sheet, _fields(columns, row))
    if key in table:
        raise ValueError(f"Duplicate {sheet} row {key}")
    table[key] = row


def round_tables(result, trusted_head_count=None, metadata=None):
    metadata = metadata or {}
    count = result.get("trusted_head_count", 1) if trusted_head_count is None else trusted_head_count
    if result.get("trusted_head_count", count) != count:
        raise ValueError("Completed-round trusted head count differs from effective configuration")
    rnd, head, clients = result["round"], result["head_client"], result["clients"]
    if not clients or head not in clients:
        raise ValueError("Completed round is empty or missing its trusted head")
    multi = result.get("direction_measurement_mode", SINGLE_HEAD) == MULTI_HEAD
    trusted = tuple(result["trusted_client_ids"]) if multi else ()
    if multi and (len(trusted) != count or count < 2):
        raise ValueError("Invalid trusted references in direction record")
    columns = workbook_columns(trusted)
    tables = {sheet: {} for sheet in columns}
    for cid in sorted(clients, key=client_number):
        role = client_role(client_number(cid), count)
        record = {**clients[cid], "round": rnd, "client_id": cid, "role": role,
                  "head_client": head, "direction_reference": result["direction_reference"]}
        if not multi:
            # Retain standalone single-head snapshots that predate classification metadata.
            record.setdefault("ground_truth", metadata.get(f"Ground Truth for {cid}", "unavailable"))
            record.setdefault("attack_type", metadata.get(f"Assigned attack for {cid}"))
            if record["direction"]["model_to_global_angle"] is None:
                record["direction"] = {**record["direction"], "model_to_global_angle": "unavailable"}
        if record["attack_type"] in (None, "None (clean)"):
            record["attack_type"] = "None"
        for sheet in COLUMNS:
            _insert(tables[sheet], sheet, columns[sheet], record)
    if multi:
        for pair in result["trusted_pairs"]:
            _insert(tables["Trusted Pairs"], "Trusted Pairs", PAIR_COLUMNS, {**pair, "round": rnd})
        _insert(tables["Direction Summary"], "Direction Summary", SUMMARY_COLUMNS,
                {**result["direction_summary"], "round": rnd})
    _validate_alignment(tables, columns, count, trusted, metadata)
    return tables


def _validate_row(columns, fields, count, trusted):
    if type(fields["round"]) is not int or fields["round"] < 1:
        raise ValueError("Invalid completed-round row")
    if "client_id" in fields:
        cid = fields["client_id"]
        if fields["role"] != client_role(client_number(cid), count):
            raise ValueError(f"Invalid Client Role for {cid}")
        group, attack = fields["ground_truth"], fields["attack_type"]
        if group != "unavailable" or trusted:
            if group not in GROUPS or (group == "Trusted") != (fields["role"] == "trusted_head"):
                raise ValueError("Invalid ground-truth classification")
            if (group == "Fake") != (attack in ATTACK_NAMES) or (group != "Fake" and attack != "None"):
                raise ValueError("Invalid attack classification")
    for header, path in columns:
        value = fields[path]
        if path in ("client_id", "role", "ground_truth", "attack_type"):
            continue
        if path in ("head_client", "client_a", "client_b"):
            client_number(value)
        elif path == "direction_reference":
            if value not in DIRECTION_REFERENCES:
                raise ValueError(f"Unsupported direction reference {value!r}")
        elif path == "direction.model_to_global_angle" and value in (None, "unavailable"):
            continue
        elif path == "clustering.pca_coordinates":
            coords = json.loads(value)
            if not isinstance(coords, list) or not coords or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in coords):
                raise ValueError("Invalid PCA coordinates")
        elif path in ("selected", "direction.zero_vector", "direction.head_zero_vector",
                      MULTI + "valid", MULTI + "zero_or_near_zero", "valid"):
            if type(value) is not bool:
                raise ValueError(f"{header} must be Boolean")
        elif path.endswith("invalid_reason"):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Invalid reason must be text")
        elif path == MULTI + "decision_status":
            if value != "Not evaluated":
                raise ValueError("Multi-head decisions are not evaluated")
        elif value is None and path.startswith((MULTI, "groups.", "fake_minus_benign_")):
            continue  # Cross-checked against validity and group coverage below.
        else:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Missing or non-finite {header}")
            if "cosine" in path and not -1 <= value <= 1:
                raise ValueError(f"Invalid {header}")
            if path.endswith(".score") and (type(value) is not int or value not in (0, 1)):
                raise ValueError(f"{header} must be binary")
            if header in ("Trust Score", "Validation Accuracy", "Head Validation Accuracy", "Membership Strength",
                          "Relative Tolerance", "Accuracy Tolerance") and not 0 <= value <= 1:
                raise ValueError(f"Invalid {header}")
            if path == "validation.example_count" and (type(value) is not int or value < 1):
                raise ValueError("Trusted validation example count must be positive")
            if path == "clustering.label" and (type(value) is not int or value < -1):
                raise ValueError("Invalid cluster label")
            if ("Norm" in header or header in ("Lower Bound", "Upper Bound", "Validation Loss", "PCA Distance to Head")) and value < 0:
                raise ValueError(f"{header} must be nonnegative")
            if ("(degrees)" in header or path.startswith("groups.")) and not 0 <= value <= 180:
                raise ValueError(f"Invalid {header}")
            if ("Count" in header or path == "total") and (type(value) is not int or value < 0):
                raise ValueError(f"Invalid {header}")


def _validate_multi_round(rnd, directions, pairs, summary, trusted):
    if not set(trusted).issubset(directions):
        raise ValueError("Missing trusted client rows")
    groups = Counter()
    valid_groups = Counter()
    for cid, row in directions.items():
        valid = row[MULTI + "valid"]
        group = row["ground_truth"]
        groups[group] += 1
        if valid:
            valid_groups[group] += 1
        if cid in trusted and not valid:
            raise ValueError(f"Invalid trusted reference {cid}")
        if valid == row[MULTI + "zero_or_near_zero"] or valid != (row[MULTI + "invalid_reason"] is None):
            raise ValueError(f"Inconsistent direction validity for {cid}")
        expected = len(trusted) - int(cid in trusted) if valid else 0
        if row[MULTI + "valid_comparisons"] != expected or row[MULTI + "update_norm"] is None:
            raise ValueError(f"Invalid comparison count or norm for {cid}")
        for name in STAT_FIELDS:
            if (row[MULTI + name] is not None) != valid:
                raise ValueError(f"Inconsistent {name} for {cid}")
        for head in trusted:
            for field in ("angles_to_trusted.", "cosine_to_trusted."):
                if (row[MULTI + field + head] is not None) != (valid and cid != head):
                    raise ValueError(f"Invalid comparison coverage for {cid} and {head}")

    for a, b in combinations(trusted, 2):
        pair = pairs[rnd, a, b]
        left, right = directions[a], directions[b]
        if not pair["valid"] or pair["invalid_reason"] is not None:
            raise ValueError("Invalid trusted pair")
        for field, path in (("angle", "angles_to_trusted."), ("cosine_similarity", "cosine_to_trusted.")):
            if not pair[field] == left[MULTI + path + b] == right[MULTI + path + a]:
                raise ValueError(f"Misaligned trusted pair {a}, {b}")
        if pair["norm_a"] != left[MULTI + "update_norm"] or pair["norm_b"] != right[MULTI + "update_norm"]:
            raise ValueError("Misaligned pair norms")
    valid_total = sum(valid_groups.values())
    if (summary["total"] != len(directions) or summary["valid_count"] != valid_total
            or summary["invalid_count"] != len(directions) - valid_total):
        raise ValueError("Invalid direction summary counts")
    for group in GROUPS:
        if summary[f"counts.{group}"] != groups[group]:
            raise ValueError(f"Invalid {group} count")
        for field in STAT_FIELDS[:-1]:
            if (summary[f"groups.{group}.{field}"] is not None) != bool(valid_groups[group]):
                raise ValueError(f"Invalid {group} statistics coverage")
    for field in ("mean_angle", "median_angle"):
        defined = bool(valid_groups["Fake"] and valid_groups["Benign"])
        if (summary["fake_minus_benign_" + field] is not None) != defined:
            raise ValueError("Invalid group difference coverage")


def _validate_alignment(tables, columns, count, trusted, metadata):
    keys = set(tables["Scores"])
    if any(set(tables[name]) != keys for name in COLUMNS):
        raise ValueError("Workbook round/client measurements are misaligned")
    rounds = {key[0] for key in keys}
    if trusted:
        expected = {(rnd, a, b) for rnd in rounds for a, b in combinations(trusted, 2)}
        if set(tables["Trusted Pairs"]) != expected or set(tables["Direction Summary"]) != {(r,) for r in rounds}:
            raise ValueError("Missing or unexpected trusted pairs or direction summaries")
    rows = {}
    for name, table in tables.items():
        rows[name] = {}
        for key, row in table.items():
            fields = _fields(columns[name], row)
            _validate_row(columns[name], fields, count, trusted)
            rows[name][key] = fields
    shared = {
        "Direction": ("head_client", "direction_reference", "direction.threshold_degrees",
                      "direction.head_vector_norm", "direction.head_zero_vector"),
        "Magnitude": ("magnitude.head_norm", "magnitude.threshold", "magnitude.lower_bound", "magnitude.upper_bound"),
        "Validation": ("validation.example_count", "validation.head_accuracy", "validation.accuracy_tolerance",
                       "validation.minimum_accuracy"),
        "Clustering": ("clustering.noise_distance_threshold",),
    }
    directions = {rnd: {} for rnd in rounds}
    references = {}
    for key, scores in rows["Scores"].items():
        rnd, cid = key
        direction = rows["Direction"][key]
        directions[rnd][cid] = direction
        for name in shared:
            component = rows[name][key]
            path = name.lower() + ".score"
            if scores[path] != component[path]:
                raise ValueError("Workbook component scores are misaligned")
            if any(scores[k] != component[k] for k in ("role", "ground_truth", "attack_type")):
                raise ValueError("Misaligned classification")
            reference = tuple(component[k] for k in shared[name])
            if name == "Clustering":
                reference += (len(json.loads(component["clustering.pca_coordinates"])),)
            if references.setdefault((rnd, name), reference) != reference:
                raise ValueError(f"Round reference measurements are misaligned in {name}")
        if trusted and scores[MULTI + "median_angle"] != direction[MULTI + "median_angle"]:
            raise ValueError("Misaligned multi-head median")
        if "direction_reference" in metadata and direction["direction_reference"] != metadata["direction_reference"]:
            raise ValueError("Completed-round direction reference differs from effective configuration")
        if (rnd, direction["head_client"]) not in keys:
            raise ValueError("Trusted head missing from completed round")
        if "Trusted head ID" in metadata and direction["head_client"] != metadata["Trusted head ID"]:
            raise ValueError("Trusted head differs from effective configuration")
        if f"Ground Truth for {cid}" in metadata:
            attack = metadata[f"Assigned attack for {cid}"]
            if (scores["ground_truth"] != metadata[f"Ground Truth for {cid}"]
                    or scores["attack_type"] != ("None" if attack == "None (clean)" else attack)):
                raise ValueError("Client classification differs from Configuration")
    if trusted:
        for rnd, clients in directions.items():
            _validate_multi_round(rnd, clients, rows["Trusted Pairs"], rows["Direction Summary"][rnd,], trusted)


class DefenseExcel:
    def __init__(self, run_dir, metadata):
        self.run_dir = Path(run_dir).resolve()
        if not self.run_dir.is_dir():
            raise ValueError("Excel output must belong to an existing current run directory")
        self.path = self.run_dir / "defense_scores.xlsx"
        self.trusted_head_count = metadata.get("Trusted Head Count", metadata.get("Trusted Client Count", 1))
        self.mode = metadata.get("direction_measurement_mode", metadata.get("Direction Measurement Mode", SINGLE_HEAD))
        self.trusted = ()
        if self.mode == MULTI_HEAD:
            total = metadata.get("Total Client Count", metadata.get("Total Clients"))
            self.trusted = get_trusted_client_ids(total, self.trusted_head_count)
            if len(self.trusted) < 2 or metadata.get("Trusted Client IDs") != ", ".join(self.trusted):
                raise ValueError("Multi-head configuration has incompatible trusted IDs")
        self.columns = workbook_columns(self.trusted)
        self.metadata = {
            **metadata,
            "direction_reference": metadata.get("direction_reference", metadata.get("Direction Vector Reference", ROUND_START_GLOBAL)),
            "Workbook semantics": "Snapshot only; editing configuration does not recalculate defenses",
            "Round-numbering convention": "1-based completed federated rounds; initial round 0 excluded",
        }
        # Flower IDs can span uint64; numeric Excel cells round away digits.
        # Normalize before both writing and checking the existing configuration.
        if self.metadata.get("Run ID") is not None:
            self.metadata["Run ID"] = str(self.metadata["Run ID"])

    def _configuration_rows(self):
        return [(key, json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list))
                 else "unavailable" if value is None else value) for key, value in self.metadata.items()]

    def _read_existing(self):
        tables = {sheet: {} for sheet in self.columns}
        if not self.path.exists():
            return tables
        book = load_workbook(self.path, read_only=True, data_only=False)
        try:
            if book.sheetnames != [*self.columns, "Configuration"]:
                raise ValueError("Existing defense workbook has unexpected sheets")
            config_rows = list(book["Configuration"].values)
            expected = [("Setting", "Value"), *self._configuration_rows()]
            if len(config_rows) != len(expected) or not all(
                    _same_row(a, b) for a, b in zip(config_rows, expected, strict=True)):
                raise ValueError("Existing workbook belongs to a different effective run configuration")
            for sheet in self.columns:
                rows = iter(book[sheet].values)
                if list(next(rows)) != headers(sheet, self.trusted):
                    raise ValueError(f"Existing {sheet} headers differ")
                for row in rows:
                    key = _key(sheet, _fields(self.columns[sheet], row))
                    if key in tables[sheet]:
                        raise ValueError("Duplicate existing round/client rows")
                    tables[sheet][key] = row
            _validate_alignment(tables, self.columns, self.trusted_head_count, self.trusted, self.metadata)
        finally:
            book.close()
        return tables

    def _style(self, sheet):
        title = sheet.title
        config = title == "Configuration"
        sheet.freeze_panes = {"Configuration": "B2", "Trusted Pairs": "D2",
                              "Direction Summary": "B2"}.get(title, "C2")
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 54
        columns = {cell.value: cell.column for cell in sheet[1]}
        for cell in sheet[1]:
            highlight = cell.value in ("Median Angle (degrees)", "Multi-Head Median Angle (degrees)",
                                       "Angle Between Round-Start Global Weights and Submitted Client Weights (degrees)")
            cell.fill = PatternFill("solid", fgColor="00665B" if highlight else "17365D")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            width = min(26, max(16, len(cell.value) + 2))
            if cell.value.startswith(("Angle to client_", "Cosine Similarity to client_")):
                width = 18
            if cell.value == "Attack Type":
                width = 23
            if cell.value.startswith("Angle Between Round-Start"):
                width = 36
            if cell.value in ("PCA Coordinates (JSON)", "Invalid Reason", "Direction Vector Reference"):
                width = 42
            sheet.column_dimensions[get_column_letter(cell.column)].width = width
        if config:
            sheet.column_dimensions["A"].width = 50
            sheet.column_dimensions["B"].width = 98
        for row in sheet.iter_rows(min_row=2):
            cid = row[columns["Client ID"] - 1].value if "Client ID" in columns else None
            for cell in row:
                header = sheet.cell(1, cell.column).value
                value = cell.value
                if isinstance(value, str):
                    cell.data_type = "s"
                    if value in COLORS and (header == "Ground Truth" or config):
                        cell.fill = PatternFill("solid", fgColor=COLORS[value])
                if config and header == "Value":
                    setting = row[0].value
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    sheet.row_dimensions[cell.row].height = min(400, 17 * (1 + len(str(value)) // 88))
                    if setting == "Data Source":
                        cell.font = Font(bold=True, color="17365D")
                        cell.fill = PatternFill("solid", fgColor="FFF0C2")
                        sheet.row_dimensions[cell.row].height = 34
                    elif "Percentage" in setting:
                        cell.number_format = "0.0000%"
                    elif type(value) is float and 0 < abs(value) < 1e-6:
                        cell.number_format = "0.000000E+00"
                elif header == "PCA Coordinates (JSON)":
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    sheet.row_dimensions[cell.row].height = 17 * (1 + len(str(value)) // 37)
                elif header in (f"Angle to {cid} (degrees)", f"Cosine Similarity to {cid}") and value is None:
                    cell.fill = PatternFill("solid", fgColor="E2E6EA")
                elif "Accuracy" in header:
                    cell.number_format = "0.0000%"
                elif "(degrees)" in header or (title == "Direction Summary" and "Angle" in header):
                    cell.number_format = '0.000000"°"'
                elif "Norm" in header or header in ("Lower Bound", "Upper Bound", "Dot Product"):
                    cell.number_format = "0.000000E+00"
                elif type(value) is float or "Cosine" in header:
                    cell.number_format = "0.000000"

    def save(self, completed_rounds):
        """Idempotent merge; fail closed and retain the last successful workbook."""
        temporary = None
        try:
            incoming = {sheet: {} for sheet in self.columns}
            for rnd, result in completed_rounds.items():
                if rnd != result["round"]:
                    raise ValueError("Completed-round key mismatch")
                if ("Trusted head ID" in self.metadata and result["head_client"] != self.metadata["Trusted head ID"]):
                    raise ValueError("Completed-round trusted head differs from effective configuration")
                if ("Validation-data source" in self.metadata and
                        result["validation_source"] != self.metadata["Validation-data source"]):
                    raise ValueError("Completed-round validation source differs from effective configuration")
                if result.get("direction_measurement_mode", SINGLE_HEAD) != self.mode:
                    raise ValueError("Direction measurement mode differs from Configuration")
                if self.trusted and tuple(result["trusted_client_ids"]) != self.trusted:
                    raise ValueError("Trusted references differ from Configuration")
                for sheet, table in round_tables(result, self.trusted_head_count, self.metadata).items():
                    incoming[sheet].update(table)
            with FileLock(str(self.run_dir / ".defense_scores.lock")):
                tables = self._read_existing()
                for sheet, table in incoming.items():
                    for key, row in table.items():
                        # Excel may round the final float bit on serialization.
                        if key in tables[sheet] and not _same_row(tables[sheet][key], row):
                            raise ValueError(f"Conflicting completed history: {key}")
                        tables[sheet][key] = row
                _validate_alignment(tables, self.columns, self.trusted_head_count, self.trusted, self.metadata)
                book = Workbook()
                book.remove(book.active)
                try:
                    for sheet, table in tables.items():
                        page = book.create_sheet(sheet)
                        page.append(headers(sheet, self.trusted))
                        for key in sorted(table, key=lambda k: (k[0], *map(client_number, k[1:]))):
                            page.append(table[key])
                        self._style(page)
                    page = book.create_sheet("Configuration")
                    page.append(["Setting", "Value"])
                    for row in self._configuration_rows():
                        page.append(row)
                    self._style(page)
                    if "Data Source" in self.metadata:
                        book.active = page
                        book.properties.title = self.metadata["Data Source"]
                    with tempfile.NamedTemporaryFile(dir=self.run_dir, prefix=".defense_scores_", suffix=".xlsx",
                                                     delete=False) as stream:
                        temporary = Path(stream.name)
                    book.save(temporary)
                    os.replace(temporary, self.path)
                finally:
                    book.close()
        except Exception as error:
            logging.getLogger("flwr").error("Failed to save defense workbook %s: %s", self.path, error)
            raise RuntimeError(f"Failed to save defense workbook {self.path}: {error}") from error
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logging.getLogger("flwr").warning("Could not remove temporary workbook %s: %s", temporary, cleanup_error)
        logging.getLogger("flwr").info("Saved completed defense results: %s", self.path)


def _same_row(left, right):
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=1e-14, abs_tol=0) if type(a) in (int, float) and type(b) in (int, float)
        else a == b for a, b in zip(left, right, strict=True))
