"""Column projections of Phase 3 and 3.1 records. No detector or threshold decisions here."""

from math import isfinite

from fl_defense.detection.defense_config import BASELINE, COMBINED
from .direction_evaluation import GRID, METHODS, METHOD_LABELS, SENSITIVITY_KEYS, TRUSTED, pool_rows


CUTOFF = "Dynamic Cutoff"
EVALUATION = "Direction Evaluation"
SENSITIVITY = "Cutoff Sensitivity"
WITHIN_SHEET = "Within MAD"
KEYS = {WITHIN_SHEET: ("round", "trusted_id"), CUTOFF: ("round",), EVALUATION: ("round", "method"),
        SENSITIVITY: ("round", *SENSITIVITY_KEYS)}

CUTOFF_FIELDS = [
    ("Trusted Group Median", "trusted_median"), ("Raw MAD", "raw_mad"),
    ("Minimum Spread", "minimum_spread"), ("Effective Spread", "effective_spread"),
    ("Spread Source", "spread_source"), ("Minimum Spread Activated", "minimum_spread_activated"),
    ("MAD Multiplier", "multiplier"), ("Angular Margin", "angular_margin"),
    ("Unclipped Dynamic Cutoff", "unclipped_cutoff"), ("Effective Dynamic Cutoff", "dynamic_cutoff"),
    ("Cutoff Clipped", "cutoff_clipped"),
]
ANALYSIS_FIELDS = [
    ("Previous Round Cutoff", "previous_cutoff"), ("Cutoff Change from Previous Round", "cutoff_change"),
    ("Maximum Benign Median Angle", "maximum_benign_angle"), ("Minimum Fake Median Angle", "minimum_fake_angle"),
    ("Separation Gap", "separation_gap"), ("Benign Safety Margin", "benign_safety_margin"),
    ("Fake Detection Margin", "fake_detection_margin"),
    ("Legacy Trusted Direction Failures", "legacy_trusted_failures"),
    ("Dynamic Trusted Direction Failures", "trusted_direction_failures"),
    ("Invalid Dynamic Exclusions", "invalid_exclusions"),
]
COUNTS = [
    ("Regular Client Count", "regular_count"), ("Benign Regular Client Count", "benign_count"),
    ("Fake Client Count", "fake_count"), ("Valid Evaluation Count", "valid_count"),
    ("Invalid Count", "invalid_count"), ("True Positives", "tp"), ("True Negatives", "tn"),
    ("False Positives", "fp"), ("False Negatives", "fn"),
]
RATES = [
    ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1 Score", "f1"),
    ("False Positive Rate", "fpr"), ("False Negative Rate", "fnr"), ("Specificity", "specificity"),
    ("Balanced Accuracy", "balanced_accuracy"), ("Evaluation Coverage", "coverage"),
]
METHOD = [("Evaluation Method", "method"), ("Operating Mode", "mode")]
COMBINED_METRICS = [("Combined " + label, "combined_" + path) for label, path in COUNTS[-4:] + RATES]
PARAMETERS = [("Cutoff Method", "cutoff_method"), ("MAD Multiplier", "multiplier"), ("Minimum Spread", "minimum_spread")]
ACTIVATIONS = ("Rounds With Minimum Spread Activated", "activated_rounds")
ROUND = ("Round", "round")
POOLED = {
    EVALUATION: ("Pooled Evaluation", [*METHOD, ("Completed Rounds", "rounds"), *COUNTS, *RATES]),
    SENSITIVITY: ("Pooled Sensitivity", [*PARAMETERS, ("Completed Rounds", "rounds"), ACTIVATIONS,
        ("Minimum Observed Cutoff", "min_cutoff"), ("Maximum Observed Cutoff", "max_cutoff"),
        ("Mean Angular Margin", "mean_margin"), ("Zero Spread Frequency", "zero_frequency"),
        *COUNTS, *RATES, *COMBINED_METRICS]),
}
SHARED = [
    ("Dynamic Cutoff", "cutoff.dynamic_cutoff"), ("Cutoff Excess", "dynamic_direction.cutoff_excess"),
    ("Dynamic Direction Score", "dynamic_direction_score"), ("Dynamic Eligible", "dynamic_eligible"),
    ("Direction Decision Changed", "direction_decision_changed"),
]
DIRECTION = [
    ("Trusted Client Absolute Deviation", "trusted_absolute_deviation"),
    ("Raw Trusted MAD", "cutoff.raw_mad"),
    *((label, "cutoff." + path) for label, path in CUTOFF_FIELDS[2:8]),
    ("Normalized Deviation", "dynamic_direction.normalized_deviation"),
    ("Distance to Cutoff", "dynamic_direction.distance_to_cutoff"),
    ("Active Direction Score", "direction.score"),
    ("Legacy Direction Decision", "legacy_direction_decision"),
    ("Dynamic Direction Decision", "dynamic_direction.decision"),
    ("Dynamic Direction Correct", "dynamic_direction_correct"),
    ("Dynamic Direction Classification", "classifications.dynamic_direction"),
]
SCORES = [
    ("Legacy Direction Score", "legacy_direction_score"), ("Active Direction Score", "active_direction_score"),
    ("Legacy Trust Score", "legacy_trust_score"), ("Dynamic Trust Score", "dynamic_trust_score"),
    ("Active Trust Score", "active_trust_score"), ("Legacy Selected", "legacy_selected"),
    ("Dynamic Selected", "dynamic_selected"), ("Actual Selected", "actual_selected"),
    ("Final Selection Changed", "final_selection_changed"),
    ("Legacy Combined Classification", "classifications.legacy_combined"),
    ("Dynamic Combined Classification", "classifications.dynamic_combined"),
    ("Actual Combined Classification", "classifications.actual_combined"),
]


MAD_FIELDS = [("Between-Client MAD", "mad_between"), ("Within-Client MAD", "mad_within"),
              ("Pairwise Median", "pairwise_median"), ("Pairwise MAD", "mad_pairwise"),
              ("Combined MAD", "combined_mad"), ("Zero Spread Indicator", "zero_spread")]
DIRECTION.extend([
    ("Individual Within-Client MAD", "individual_within_mad"),
    ("Between-Client Absolute Deviation", "trusted_absolute_deviation"),
    *(("Group Within-Client MAD" if key == "mad_within" else label, "cutoff." + key)
      for label, key in MAD_FIELDS),
    ("Combined MAD Multiplier", f"cutoff.methods.{COMBINED}.multiplier"),
    ("Combined Angular Margin", f"cutoff.methods.{COMBINED}.angular_margin"),
    ("Combined Dynamic Cutoff", f"cutoff.methods.{COMBINED}.dynamic_cutoff"),
    ("Combined Normalized Deviation", f"direction_methods.{COMBINED}.normalized_deviation"),
    ("Combined Cutoff Excess", f"direction_methods.{COMBINED}.cutoff_excess"),
    ("Combined Distance to Cutoff", f"direction_methods.{COMBINED}.distance_to_cutoff"),
])
for method, label in METHOD_LABELS.items():
    path = f"direction_methods.{method}."
    score = (label + " Direction Score", path + "score")
    DIRECTION.extend([score, (label + " Classification", f"classifications.{method}_direction")])
    classification_title = label + (" Classification" if method == COMBINED else " Combined Classification")
    SCORES.extend([score, (label + " Trust Score", path + "trust_score"), (label + " Selected", path + "selected"),
                   (classification_title, f"classifications.{method}_combined")])


def within_rows(record):
    stats = record["dynamic_direction"]
    for cid, mad in stats["individual_within_mad"].items():
        measurement = record["clients"][cid]["multi_head_direction"]
        yield {"round": record["round"], "trusted_id": cid, "angles": measurement["angles_to_trusted"],
               "median": measurement["median_angle"], "deviations": stats["within_deviations"][cid],
               "valid_count": measurement["valid_comparisons"], "individual_within_mad": mad,
               "mad_within": stats["mad_within"]}


def add_columns(sheets, trusted, sensitivity):
    sheets["Direction"] = [(title, "legacy_direction_score" if path == "direction.score" else path)
                           for title, path in sheets["Direction"]] + DIRECTION + SHARED
    sheets["Scores"].extend(SCORES + SHARED)
    sheets[CUTOFF] = [
        ROUND, ("Trusted Client Count", "trusted_count"), ("Valid Trusted Client Count", "valid_trusted_count"),
        *((f"Median Angle {cid}", f"trusted_angles.{cid}") for cid in trusted),
        *((f"Absolute Deviation {cid}", f"trusted_absolute_deviations.{cid}") for cid in trusted),
        *((f"Individual Within MAD {cid}", f"individual_within_mad.{cid}") for cid in trusted),
        *MAD_FIELDS, ("Between MAD Squared", "between_squared"), ("Within MAD Squared", "within_squared"),
        ("Sum of Squared MAD Components", "sum_squared"),
        ("Previous Phase 3 Effective Spread", f"methods.{BASELINE}.effective_spread"),
        ("Minimum Spread Activated for Previous Method", f"methods.{BASELINE}.minimum_spread_activated"),
        ("Previous Minimum Spread", f"methods.{BASELINE}.minimum_spread"),
        *((label + " " + title, f"methods.{method}.{key}") for method, label in METHOD_LABELS.items()
          for title, key in (("Multiplier", "multiplier"), ("Angular Margin", "angular_margin"),
                             ("Cutoff", "dynamic_cutoff"), ("Trusted Failures", "trusted_failure_count"))),
        ("Active Dynamic Method", "active_method"), ("Active Dynamic Cutoff", "dynamic_cutoff"),
        ("Previous Round Active Cutoff", "previous_cutoff"), ("Cutoff Change", "cutoff_change"),
        *CUTOFF_FIELDS, *ANALYSIS_FIELDS,
    ]
    sheets[WITHIN_SHEET] = [
        ROUND, ("Trusted Client ID", "trusted_id"),
        *((f"Angle to {cid}", f"angles.{cid}") for cid in trusted),
        ("Individual Median Angle", "median"),
        *((f"Absolute Deviation to {cid}", f"deviations.{cid}") for cid in trusted),
        ("Valid Comparison Count", "valid_count"), ("Individual Within-Client MAD", "individual_within_mad"),
        ("Trusted Group Within-Client MAD", "mad_within"),
    ]
    sheets[EVALUATION] = [ROUND, *METHOD, *COUNTS, *RATES]
    if sensitivity:
        sheets[SENSITIVITY] = [ROUND, *PARAMETERS, ("Dynamic Cutoff", "dynamic_cutoff"),
                               ("Angular Margin", "angular_margin"), ("Zero Spread Indicator", "zero_spread"),
                               ACTIVATIONS, *COUNTS, *RATES, *COMBINED_METRICS]


def pooled_tables(tables, columns):
    for sheet, (title, fields) in POOLED.items():
        if sheet not in tables:
            continue
        paths = [path for _, path in columns[sheet]]
        data = (dict(zip(paths, row, strict=True)) for _, row in sorted(tables[sheet].items()))
        keys = ("method", "mode") if sheet == EVALUATION else SENSITIVITY_KEYS
        yield title, fields, pool_rows(data, keys)


_FLAGS = {"legacy_selected", "dynamic_selected", "actual_selected", "dynamic_eligible",
          "direction_decision_changed", "final_selection_changed", "dynamic_direction_correct",
          "minimum_spread_activated", "cutoff_clipped", "cutoff.minimum_spread_activated"}
_NULLABLE = {"dynamic_direction_score", "dynamic_trust_score", "trusted_absolute_deviation",
             "direction_decision_changed", "dynamic_direction_correct", "dynamic_direction.normalized_deviation",
             "dynamic_direction.distance_to_cutoff", "dynamic_direction.cutoff_excess",
             *(path for _, path in RATES), *(path for _, path in ANALYSIS_FIELDS[:7])}
_TEXT = {"method": set(METHODS.values()), "mode": {"shadow", "enforce"}, "spread_source": {"MAD", "Minimum Spread", *METHOD_LABELS.values()},
         "legacy_direction_decision": {"Pass", "Suspicious"}, "dynamic_direction.decision": {"Pass", "Suspicious", "Invalid"}}
_TEXT["cutoff.spread_source"] = _TEXT["spread_source"]


def validate_field(path, value, fields):
    if path == "trusted_id":
        return  # Exact set of IDs checked by validate_history.
    if path.startswith(("angles.", "deviations.")):
        if (value is None) != (path.split(".")[1] == fields["trusted_id"]):
            raise ValueError("Incomplete within-client measurements")
        if value is None:
            return
    if value is None:
        if (path in _NULLABLE or path in ("individual_within_mad", "minimum_spread", "cutoff.minimum_spread")
                or path in {"combined_" + key for _, key in RATES}
                or (path.startswith("direction_methods.") and not path.endswith(".selected"))):
            return
        if (path in ("trust_score", "active_trust_score", "direction.score", "active_direction_score")
                and fields.get("dynamic_eligible") is False):
            return
    if path in ("active_method", "cutoff_method"):
        valid = value in METHOD_LABELS
    elif path in _FLAGS or path.endswith((".selected", ".minimum_spread_activated", "zero_spread")):
        valid = type(value) is bool
    elif path.startswith("classifications."):
        valid = value in ("TP", "TN", "FP", "FN", TRUSTED, "Invalid")
    elif path in _TEXT:
        valid = value in _TEXT[path]
    elif path.endswith(("_direction_score", ".score")):
        valid = type(value) is int and value in (0, 1)
    else:
        valid = type(value) in (int, float) and isfinite(value)
    if not valid:
        raise ValueError(f"Invalid dynamic field {path}: {value!r}")


CLIENT_FIELDS = {path for _, path in DIRECTION + SHARED + SCORES} - {"direction.score"}


def validate_history(tables, rounds, trusted):
    if set(tables[WITHIN_SHEET]) != {(r, h) for r in rounds for h in trusted}:
        raise ValueError("Missing or unexpected within MAD rows")
    if set(tables[CUTOFF]) != {(r,) for r in rounds}:
        raise ValueError("Missing or unexpected cutoff rows")
    if set(tables[EVALUATION]) != {(r, m) for r in rounds for m in METHODS.values()}:
        raise ValueError("Incomplete evaluation methods")
    if SENSITIVITY in tables and set(tables[SENSITIVITY]) != {(r, *point) for r in rounds for point in GRID}:
        raise ValueError("Incomplete sensitivity grid")


def validate_client(scores, direction, cutoff, enforce):
    for path in ("legacy_direction_score", *(p for _, p in SHARED)):
        if scores[path] != direction[path]:
            raise ValueError(f"Direction and scores differ for {path}")
    eligible = scores["dynamic_eligible"]
    for method in METHOD_LABELS:
        prefix = f"direction_methods.{method}."
        if (scores[prefix + "score"] != direction[prefix + "score"]
                or eligible != (scores[prefix + "score"] is not None)
                or eligible != (scores[prefix + "trust_score"] is not None)
                or (not eligible and scores[prefix + "selected"])):
            raise ValueError("Inconsistent alternative method outcome")
    prefix = f"direction_methods.{cutoff['active_method']}."
    if (scores[prefix + "score"] != scores["dynamic_direction_score"]
            or scores[prefix + "trust_score"] != scores["dynamic_trust_score"]
            or scores[prefix + "selected"] != scores["dynamic_selected"]):
        raise ValueError("Inconsistent configured method outcome")
    if (eligible != direction["multi_head_direction.valid"]
            or eligible != (scores["dynamic_direction_score"] is not None)
            or eligible != (scores["dynamic_trust_score"] is not None)
            or (not eligible and scores["dynamic_selected"])
            or direction["dynamic_direction.decision"] != direction["multi_head_direction.decision_status"]
            or scores["cutoff.dynamic_cutoff"] != cutoff["dynamic_cutoff"]):
        raise ValueError("Inconsistent dynamic eligibility or cutoff")
    source = "dynamic" if enforce else "legacy"
    for name, active, alias in (("direction_score", "active_direction_score", "direction.score"),
                                ("trust_score", "active_trust_score", "trust_score"),
                                ("selected", "actual_selected", "selected")):
        if not scores[active] == scores[alias] == scores[f"{source}_{name}"]:
            raise ValueError(f"Inconsistent active {name}")
