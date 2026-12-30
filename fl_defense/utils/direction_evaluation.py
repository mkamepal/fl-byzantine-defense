"""Reporting-only regular-client metrics and sensitivity from completed rounds."""

from collections import Counter, defaultdict
from itertools import product

from fl_defense.detection.combined import direction_trust_options
from fl_defense.detection.defense_config import BASELINE, COMBINED, PAIRWISE, WITHIN
from fl_defense.detection.dynamic_direction import method_cutoff, score_dynamic_direction
from fl_defense.utils.defense_confusion import _metrics


METHOD_LABELS = {BASELINE: "Previous Phase 3", PAIRWISE: "Pairwise MAD",
                 WITHIN: "Within MAD", COMBINED: "Combined MAD"}
METHODS = {
    "legacy_direction": "Legacy Direction",
    **{f"{m}_direction": f"{label} Direction" for m, label in METHOD_LABELS.items()},
    "legacy_combined": "Legacy Combined Defense",
    **{f"{m}_combined": f"{label} Combined Defense" for m, label in METHOD_LABELS.items()},
    "actual_combined": "Actual Combined Defense",
}
MULTIPLIERS = (1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5.)
SPREADS = (0., .1, .25, .5, .75, 1., 1.5, 2.)
SWEEP = tuple(i / 10 for i in range(10, 81))
GRID = (*product((BASELINE,), MULTIPLIERS, SPREADS), *product((PAIRWISE, WITHIN, COMBINED), SWEEP, (None,)))
SENSITIVITY_KEYS = ("cutoff_method", "multiplier", "minimum_spread")
TRUSTED = "Trusted - Diagnostic Only"


def classification(group, passed):
    if group == "Trusted":
        return TRUSTED
    if passed is None:
        return "Invalid"
    if group == "Fake":
        return "FN" if passed else "TP"
    return "TN" if passed else "FP"


def evaluation_metrics(tp, tn, fp, fn, benign_count, fake_count):
    metrics = _metrics([[tn, fp], [fn, tp]])
    regular = benign_count + fake_count
    valid = metrics["observations"]
    specificity = tn / (tn + fp) if tn + fp else None
    recall = metrics["malicious_recall"]
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {
        "regular_count": regular, "benign_count": benign_count, "fake_count": fake_count,
        "valid_count": valid, "invalid_count": regular - valid,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": metrics["accuracy"],
        "precision": metrics["malicious_precision"], "recall": recall, "f1": metrics["malicious_f1"],
        "fpr": fp / (fp + tn) if fp + tn else None, "fnr": fn / (fn + tp) if fn + tp else None,
        "specificity": specificity, "balanced_accuracy": balanced, "coverage": valid / regular if regular else None,
    }


def _evaluate(labels, groups):
    counts = Counter(labels)
    return evaluation_metrics(counts["TP"], counts["TN"], counts["FP"], counts["FN"],
                              groups["Benign"], groups["Fake"])


def pool_rows(rows, keys):
    """Pool counts before computing any rate. Keep distinct operating points separate."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)

    def totals(group, prefix=""):
        counts = [sum(r[prefix + key] for r in group) for key in ("tp", "tn", "fp", "fn")]
        result = evaluation_metrics(*counts, sum(r["benign_count"] for r in group),
                                    sum(r["fake_count"] for r in group))
        return {prefix + key: value for key, value in result.items()}

    pooled = []
    for identity, group in grouped.items():
        result = dict(zip(keys, identity, strict=True), rounds=len(group))
        if "minimum_spread" in keys:
            result.update(totals(group, "combined_"))
            result.update(activated_rounds=sum(r["activated_rounds"] for r in group),
                          min_cutoff=min(r["dynamic_cutoff"] for r in group),
                          max_cutoff=max(r["dynamic_cutoff"] for r in group),
                          mean_margin=sum(r["angular_margin"] for r in group) / len(group),
                          zero_frequency=sum(r["zero_spread"] for r in group) / len(group))
        pooled.append({**result, **totals(group)})
    return pooled


def sensitivity_rows(record, groups):
    """Replay only scalar outcomes, keeping both labels and tuning outside live scoring."""
    stats = record["dynamic_direction"]
    clients = record["clients"]
    options = direction_trust_options(clients, record["trust_policy"])
    samples = [(cid, c["ground_truth"], c["multi_head_direction"]) for cid, c in clients.items()
               if c["ground_truth"] != "Trusted"]
    for method, multiplier, floor in GRID:
        point = method_cutoff(stats, method, multiplier, floor)
        labels, combined = [], []
        for cid, group, measurement in samples:
            score = score_dynamic_direction(measurement, point)["score"]
            selected = options[score][cid]["selected"] if score is not None else None
            labels.append(classification(group, score))
            combined.append(classification(group, selected))
        yield {"cutoff_method": method, "multiplier": multiplier, "minimum_spread": floor,
               "dynamic_cutoff": point["dynamic_cutoff"], "angular_margin": point["angular_margin"],
               "zero_spread": point["zero_spread"], "activated_rounds": int(point["minimum_spread_activated"]),
               **_evaluate(labels, groups),
               **{"combined_" + k: v for k, v in _evaluate(combined, groups).items()}}


def cutoff_change(current, previous):
    return {"previous_cutoff": previous, "cutoff_change": current - previous if previous is not None else None}


def complete_dynamic_report(record, previous=None):
    """Join ground truth only here, after both choices and actual aggregation are final."""
    stats = record["dynamic_direction"]
    clients = record["clients"]
    for cid, client in clients.items():
        valid = client["dynamic_eligible"]
        decisions = {
            "legacy_direction": client["legacy_direction_score"],
            "dynamic_direction": client["dynamic_direction_score"],
            "legacy_combined": client["legacy_selected"],
            "dynamic_combined": client["dynamic_selected"] if valid else None,
            "actual_combined": client["selected"] if client["trust_score"] is not None else None,
        }
        for method, row in client["direction_methods"].items():
            decisions[method + "_direction"] = row["score"]
            decisions[method + "_combined"] = row["selected"] if valid else None
        client["individual_within_mad"] = stats["individual_within_mad"].get(cid)
        labels = {key: classification(client["ground_truth"], passed) for key, passed in decisions.items()}
        client["classifications"] = labels
        label = labels["dynamic_direction"]
        client["dynamic_direction_correct"] = None if label in (TRUSTED, "Invalid") else label in ("TP", "TN")
        client["trusted_absolute_deviation"] = stats["trusted_absolute_deviations"].get(cid)

    summary = record["direction_summary"]
    groups = summary["counts"]
    cutoff = stats["dynamic_cutoff"]
    benign = summary["groups"]["Benign"]["maximum_angle"]
    fake = summary["groups"]["Fake"]["minimum_angle"]
    prior = previous["dynamic_direction"]["dynamic_cutoff"] if previous is not None else None
    record["cutoff_analysis"] = {
        **cutoff_change(cutoff, prior), "maximum_benign_angle": benign, "minimum_fake_angle": fake,
        "separation_gap": summary["separation_gap"],
        "benign_safety_margin": cutoff - benign if benign is not None else None,
        "fake_detection_margin": fake - cutoff if fake is not None else None,
        "trusted_direction_failures": len(stats["trusted_failures"]),
        "legacy_trusted_failures": sum(clients[cid]["legacy_direction_score"] == 0 for cid in stats["trusted_angles"]),
        "invalid_exclusions": len(stats["invalid_clients"]),
    }
    # Keep the Phase 3 JSON keys for the configured method, without counting it twice.
    aliases = {stats["method"] + "_" + kind: "dynamic_" + kind for kind in ("direction", "combined")}
    record["direction_evaluation"] = {
        aliases.get(key, key): {"method": name, "mode": stats["mode"],
              **_evaluate((c["classifications"][key] for c in clients.values()), groups)}
        for key, name in METHODS.items()
    }
    if stats["save_cutoff_analysis"]:
        record["cutoff_sensitivity"] = list(sensitivity_rows(record, groups))


def pooled_report(records):
    return {
        "rounds": [r["round"] for r in records],
        "direction_evaluation": pool_rows(
            (row for r in records for row in r["direction_evaluation"].values()), ("method", "mode")),
        "cutoff_sensitivity": pool_rows(
            (row for r in records for row in r.get("cutoff_sensitivity", [])), SENSITIVITY_KEYS),
    }


def log_dynamic_direction(logger, record):
    tag = "detection/dynamic_direction"
    stats = record["dynamic_direction"]
    rnd = record["round"]
    for key in ("trusted_median", "raw_mad", "effective_spread", "dynamic_cutoff", "angular_margin",
                "minimum_spread_activated", "mad_between", "mad_within", "mad_pairwise", "combined_mad",
                "pairwise_median", "zero_spread"):
        logger.scalar(f"{tag}/{key}", float(stats[key]), rnd)
    for key in ("trusted_direction_failures", "legacy_trusted_failures", "invalid_exclusions"):
        logger.scalar(f"{tag}/{key}", record["cutoff_analysis"][key], rnd)
    for method, point in stats["methods"].items():
        for key in ("dynamic_cutoff", "angular_margin", "trusted_failure_count", "zero_spread"):
            logger.scalar(f"{tag}/{method}/{key}", float(point[key]), rnd)
    for cid, c in record["clients"].items():
        normalized = c["direction_methods"][COMBINED]["normalized_deviation"]
        if normalized is not None:
            logger.scalar(f"{tag}/{COMBINED}/{cid}/normalized_deviation", normalized, rnd)
        if c["individual_within_mad"] is not None:
            logger.scalar(f"{tag}/{cid}/within_mad", c["individual_within_mad"], rnd)
    for method, values in record["direction_evaluation"].items():
        for key in ("fpr", "recall", "f1", "coverage"):
            if values[key] is not None:
                logger.scalar(f"{tag}/{method}/{key}", values[key], rnd)
                if method.startswith("dynamic_"):
                    alias = method.replace("dynamic", stats["method"], 1)
                    logger.scalar(f"{tag}/{alias}/{key}", values[key], rnd)
