"""Offline replay of scalar Phase 2/3 workbooks. Imports no Flower or TensorFlow runtime."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

from fl_defense.detection.combined import attach_method_trust
from fl_defense.detection.defense_config import COMBINED, MULTI_HEAD, ROUND_START_GLOBAL, DefenseConfig, finite_range
from fl_defense.detection.direction import angle_statistics
from fl_defense.detection.dynamic_direction import detect_direction_methods
from fl_defense.detection.parameters import client_number
from fl_defense.utils import dynamic_excel as excel
from fl_defense.utils.defense_excel import DefenseExcel
from fl_defense.utils.direction_evaluation import METHOD_LABELS, pooled_report
from fl_defense.utils.direction_reporting import complete_direction_report
from fl_defense.utils.weight_archive import _publish


def _read(sheet, *keys):
    rows = iter(sheet.values)
    header = next(rows)
    if len(set(header)) != len(header):
        raise ValueError(f"Duplicate {sheet.title} columns")
    data = {}
    for row in rows:
        fields = dict(zip(header, row, strict=True))
        key = tuple(fields[k] for k in keys)
        if key in data:
            raise ValueError(f"Duplicate {sheet.title} row {key}")
        data[key] = fields
    return data


def _measurement(row, heads):
    cid = row["Client ID"]
    if row["Direction Vector Reference"] != ROUND_START_GLOBAL:
        raise ValueError("Replay requires round-start global angles")
    valid = row["Direction Valid"]
    angles = {h: row[f"Angle to {h} (degrees)"] for h in heads}
    values = []
    for h, angle in angles.items():
        if valid and cid != h:
            finite_range(f"Missing or invalid angle from {cid} to {h}", angle, 0, 180)
            values.append(angle)
        elif angle is not None:
            raise ValueError(f"Unexpected self or invalid comparison {cid}, {h}")
    if type(valid) is not bool or len(values) != row["Valid Comparison Count"]:
        raise ValueError(f"Incorrect comparison count for {cid}")
    median = row["Median Angle (degrees)"]
    if valid:
        finite_range("Stored median", median, 0, 180)
        if not math.isclose(angle_statistics(values)["median_angle"], median, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Stored median differs from angles for {cid}")
    elif median is not None or not row["Invalid Reason"]:
        raise ValueError(f"Invalid direction must have a blank median and a reason for {cid}")
    return {"valid": valid, "median_angle": median, "valid_comparisons": len(values),
            "angles_to_trusted": angles, "invalid_reason": row["Invalid Reason"]}


def replay_workbook(path, combined_multiplier=None):
    """Return source conditions and completed scalar comparisons without changing the source."""
    path = Path(path).resolve()
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if not {"Direction", "Trusted Pairs", "Scores", "Configuration"} <= set(book.sheetnames):
            raise ValueError("Insufficient trusted pairwise measurements. Require Direction, Trusted Pairs, "
                             "Scores and Configuration sheets from a multi-head run.")
        meta = dict(book["Configuration"].values)
        directions = _read(book["Direction"], "Round", "Client ID")
        scores = _read(book["Scores"], "Round", "Client ID")
        pairs = _read(book["Trusted Pairs"], "Round", "Trusted Client A", "Trusted Client B")
    finally:
        book.close()
    if not directions or directions.keys() != scores.keys():
        raise ValueError("Empty or misaligned Direction and Scores histories")
    heads = sorted(meta["Trusted Client IDs"].split(", "), key=client_number)
    rounds = sorted({rnd for rnd, _ in directions})
    expected = {(r, a, b) for r in rounds for a, b in combinations(heads, 2)}
    if len(heads) < 3 or pairs.keys() != expected:
        raise ValueError("Insufficient or duplicated trusted pairwise measurements. "
                         "Need at least three heads and every unique pair in each round.")
    # Phase 2 had no cutoff settings. Use the documented replay defaults only for
    # new analysis parameters. Trust policy and observed labels must come from the file.
    params = {key: meta[key] for key in ("trust_threshold", "trust_weight_clustering",
              "trust_weight_magnitude", "trust_weight_direction", "trust_weight_validation")}
    for key in ("direction_mad_multiplier", "direction_min_spread_degrees", "direction_combined_mad_multiplier",
                "direction_within_mad_multiplier", "direction_pairwise_mad_multiplier"):
        if key in meta:
            params[key] = meta[key]
    if combined_multiplier is not None:
        params["direction_combined_mad_multiplier"] = combined_multiplier
    cfg = DefenseConfig(**params)
    policy = {"threshold": cfg.trust_threshold, "weights": cfg.weights}
    conditions = json.loads(meta.get("Experiment configuration (including attacks)", "{}"))
    mode = meta.get("Direction Detection Mode", "legacy")
    info = {"Source": str(path), "Run ID": meta.get("Run ID"), "Model": meta.get("Model"),
            "Dataset": meta.get("Dataset"), "Partition": conditions.get("partition-method"),
            "Client Count": meta["Total Client Count"], "Trusted Count": len(heads),
            "Fake Client Count": meta["Fake Client Count"], "Original Mode": mode,
            "Original Method": meta.get("Direction Cutoff Method"), "Threshold": cfg.trust_threshold,
            "Trust Weights": json.dumps(cfg.weights), "Previous Floor": cfg.direction_min_spread_degrees,
            **{METHOD_LABELS[k] + " Multiplier": v for k, v in cfg.multipliers.items()}}
    classes = {}
    records = []
    for rnd in rounds:
        clients, measurements = {}, {}
        for _, cid in sorted((key for key in directions if key[0] == rnd), key=lambda key: client_number(key[1])):
            row, score = directions[rnd, cid], scores[rnd, cid]
            measurements[cid] = _measurement(row, heads)
            group = row["Ground Truth"]
            identity = {"ground_truth": group, "attack_type": row["Attack Type"]}
            if (group not in ("Trusted", "Benign", "Fake") or (group == "Trusted") != (cid in heads)
                    or score["Ground Truth"] != group or score["Attack Type"] != row["Attack Type"]
                    or meta.get("Ground Truth for " + cid, group) != group
                    or classes.setdefault(cid, identity) != identity):
                raise ValueError(f"Inconsistent client assignment for {cid}")
            legacy = row["Legacy Direction Score"]
            selected = score.get("Legacy Selected", score["Selected"])
            if (type(legacy) is not int or legacy not in (0, 1) or type(selected) is not bool
                    or type(score["Selected"]) is not bool):
                raise ValueError(f"Missing legacy or actual outcomes for {cid}")
            clients[cid] = {"multi_head_direction": measurements[cid], "legacy_direction_score": legacy,
                            "legacy_selected": selected, "selected": score["Selected"],
                            "trust_score": score["Trust Score"],
                            **{name: {"score": score[name.title() + " Score"]}
                               for name in ("clustering", "magnitude", "validation")}}
        for a, b in combinations(heads, 2):
            pair = pairs[rnd, a, b]
            if a not in measurements or b not in measurements or pair["Valid Comparison"] is not True or (
                    pair["Angle (degrees)"] != measurements[a]["angles_to_trusted"][b]):
                raise ValueError(f"Missing or inconsistent trusted pair {a}, {b} in round {rnd}")
        stats, decisions = detect_direction_methods(measurements, heads, COMBINED, cfg.multipliers,
                                                    cfg.direction_min_spread_degrees)
        attach_method_trust(clients, decisions, policy)
        for cid, client in clients.items():
            outcome = client["direction_methods"][COMBINED]
            client.update(dynamic_eligible=outcome["valid"], dynamic_selected=outcome["selected"],
                          dynamic_direction_score=outcome["score"])
        record = {"round": rnd, "clients": clients, "trust_policy": policy, "trusted_client_ids": heads,
                  "direction_measurement_mode": MULTI_HEAD,
                  "dynamic_direction": {**stats, "mode": mode, "save_cutoff_analysis": True}}
        complete_direction_report(record, classes, records[-1] if records and records[-1]["round"] == rnd - 1 else None)
        records.append(record)
    if len(classes) == info["Client Count"] and sum(c["ground_truth"] == "Fake" for c in classes.values()) != info["Fake Client Count"]:
        raise ValueError("Fake client count disagrees with the workbook assignments")
    return info, records


def analyze(inputs, output, combined_multiplier=None):
    if not inputs:
        raise ValueError("Provide at least one input workbook")
    output = Path(output).resolve()
    if output.exists() or output in [Path(p).resolve() for p in inputs]:
        raise FileExistsError(f"Choose an unused output path. Refusing to overwrite {output}")
    if output.suffix.lower() != ".xlsx":
        raise ValueError("Output must be an .xlsx workbook")
    book = Workbook()
    book.remove(book.active)
    tables = defaultdict(list)
    columns = {}
    for index, path in enumerate(inputs, 1):
        try:
            info, records = replay_workbook(path, combined_multiplier)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: cannot replay workbook. Check trusted measurements and settings. {exc}") from exc
        pooled = pooled_report(records)
        tables["Experiments"].append({"Experiment": index, **info})
        sheets = {"Direction": [], "Scores": []}
        heads = records[0]["trusted_client_ids"]
        excel.add_columns(sheets, heads, True)
        for title in (excel.CUTOFF, excel.WITHIN_SHEET):
            for label, field in sheets[title]:
                columns.setdefault(title, {})[label] = field
        for title in (excel.EVALUATION, excel.SENSITIVITY):
            columns[title] = dict(sheets[title])
        for title, key in ((excel.EVALUATION, "direction_evaluation"), (excel.SENSITIVITY, "cutoff_sensitivity")):
            name, fields = excel.POOLED[title]
            columns[name] = dict(fields)
            for row in pooled[key]:
                tables[name].append({"Experiment": index, "Fake Client Count in Run": info["Fake Client Count"], **row})
        for record in records:
            base = {"Experiment": index, "round": record["round"]}
            stats = record["dynamic_direction"]
            tables[excel.CUTOFF].append({**base, **stats, "active_method": COMBINED, **record["cutoff_analysis"]})
            for title, rows in ((excel.WITHIN_SHEET, excel.within_rows(record)),
                                (excel.EVALUATION, record["direction_evaluation"].values()),
                                (excel.SENSITIVITY, record["cutoff_sensitivity"])):
                tables[title].extend({**base, **row} for row in rows)
            for cid, client in record["clients"].items():
                for key, outcome in client["direction_methods"].items():
                    tables["Client Comparison"].append({
                        "Experiment": index, "Round": record["round"], "Client ID": cid,
                        "Ground Truth": client["ground_truth"], "Attack Type": client["attack_type"],
                        "Cutoff Method": key, "Median Angle": outcome["median_angle"],
                        "Dynamic Cutoff": stats["methods"][key]["dynamic_cutoff"],
                        "Direction Score": outcome["score"], "Trust Score": outcome["trust_score"],
                        "Selected": outcome["selected"], "Direction Classification": client["classifications"][key+"_direction"],
                        "Combined Classification": client["classifications"][key+"_combined"],
                        "Invalid Reason": outcome["invalid_reason"], "Actual Selected": client["selected"]})
    for name in ("Pooled Evaluation", "Experiments", excel.CUTOFF, excel.WITHIN_SHEET, "Client Comparison",
                 excel.EVALUATION, "Pooled Sensitivity", excel.SENSITIVITY):
        sheet = book.create_sheet(name)
        rows = tables[name]
        fields = [("Experiment", "Experiment")]
        if name.startswith("Pooled"):
            fields.append(("Fake Client Count in Run", "Fake Client Count in Run"))
        if name in columns:
            fields.extend(columns[name].items())
        else:
            fields = [(k, k) for k in rows[0]]
        sheet.append([label for label, _ in fields])
        for row in rows:
            # Workbooks with different head counts share the union of ID columns.
            values = []
            for _, field in fields:
                value = row
                for key in field.split("."):
                    value = value.get(key)
                    if value is None:
                        break
                values.append(value)
            sheet.append(values)
        DefenseExcel._style(sheet)
        sheet.freeze_panes = "D2" if name != "Experiments" else "B2"
        if name != "Experiments":
            sheet.column_dimensions["A"].width = 14
        if name == "Pooled Evaluation":
            sheet.column_dimensions["C"].width = 40
        if name == "Experiments":
            sheet.column_dimensions["B"].width = 80
            for cell in sheet["B"][1:]:
                cell.alignment = Alignment(wrap_text=True)
                sheet.row_dimensions[cell.row].height = 48
            for cell in sheet[1]:
                if cell.value == "Trust Weights":
                    sheet.column_dimensions[get_column_letter(cell.column)].width = 78
    output.parent.mkdir(parents=True, exist_ok=True)
    _publish(output, book.save)
    book.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", action="extend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined-multiplier", type=float, help="Explicit replay override for all inputs")
    args = parser.parse_args()
    try:
        analyze(args.input, args.output, args.combined_multiplier)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved offline comparisons to {args.output}")
