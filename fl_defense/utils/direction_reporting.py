"""Server-only diagnostics. Ground truth is joined after selection and evaluation."""

from collections import Counter

import numpy as np

from fl_defense.data.client_identity import client_id, is_trusted_client, trusted_ids_from_config
from fl_defense.detection.defense_config import BASELINE, ENFORCE, MULTI_HEAD, ROUND_START_GLOBAL, SINGLE_HEAD, DefenseConfig
from fl_defense.detection.direction import angle_statistics
from fl_defense.detection.parameters import client_number
from fl_defense.utils.defense_confusion import DEFENSES, load_run_assignments
from fl_defense.utils.direction_evaluation import complete_dynamic_report, log_dynamic_direction
from fl_defense.utils.weight_archive import _publish


GROUPS = ("Trusted", "Benign", "Fake")


def classify_clients(run_dir, config):
    trusted = trusted_ids_from_config(config)
    assignments = load_run_assignments(run_dir, config)
    classes = {}
    for i in range(config["num-clients"]):
        cid = client_id(i)
        attack = assignments.get(cid)
        if is_trusted_client(cid, trusted):
            if attack is not None:
                raise ValueError(f"Trusted client {cid} has an attack assignment")
            group = "Trusted"
        else:
            group = "Fake" if attack else "Benign"
        classes[cid] = {"ground_truth": group, "attack_type": attack}
    return classes


def reporting_metadata(config, classes):
    """Stable Setting/Value rows for the entire population, including absent clients."""
    ids = sorted(classes, key=client_number)
    total = config["num-clients"]
    groups = {name: [cid for cid in ids if classes[cid]["ground_truth"] == name] for name in GROUPS}
    heads, benign, fake = (groups[name] for name in GROUPS)
    if (ids != [client_id(i) for i in range(total)] or tuple(heads) != trusted_ids_from_config(config)
            or len(heads) + len(benign) + len(fake) != total):
        raise ValueError("Ground truth must partition the configured client population")
    h = len(heads)
    regular = total - h
    pairs = h * (h - 1) // 2
    mode = config.get("direction-measurement-mode", SINGLE_HEAD)
    multi = mode == MULTI_HEAD
    cfg = DefenseConfig.from_config(config)
    enforce = cfg.direction_detection_mode == ENFORCE
    rows = {
        "Total Client Count": total, "Trusted Client Count": h, "Benign Regular Client Count": len(benign),
        "Fake Client Count": len(fake), "Total Benign Including Trusted": total - len(fake),
        "Regular Client Count": regular, "Attack Eligible Client Count": regular,
        "Trusted Client IDs": ", ".join(heads), "Benign Regular Client IDs": ", ".join(benign) or "None",
        "Fake Client IDs": ", ".join(fake) or "None",
        "Trusted Client Percentage": h / total, "Benign Regular Client Percentage": len(benign) / total,
        "Fake Client Percentage": len(fake) / total,
        "Fake Percentage Among Regular Clients": len(fake) / regular if regular else None,
        "Direction Measurement Mode": mode,
        "Direction Detection Mode": cfg.direction_detection_mode,
        "Direction Cutoff Method": cfg.direction_cutoff_method,
        "Direction MAD Multiplier": cfg.direction_mad_multiplier,
        "Direction Minimum Spread Degrees": cfg.direction_min_spread_degrees,
        "Previous MAD Multiplier": cfg.direction_mad_multiplier,
        "Previous Minimum Spread": cfg.direction_min_spread_degrees,
        "Pairwise MAD Multiplier": cfg.direction_pairwise_mad_multiplier,
        "Within MAD Multiplier": cfg.direction_within_mad_multiplier,
        "Combined MAD Multiplier": cfg.direction_combined_mad_multiplier,
        "Between MAD Enabled": cfg.dynamic_enabled, "Within MAD Enabled": cfg.dynamic_enabled,
        "Combined MAD Formula": "hypot(MAD_between, MAD_within)",
        "Minimum Spread Applied to Active Method": cfg.dynamic_enabled and cfg.direction_cutoff_method == BASELINE,
        "Active Aggregation Method": cfg.direction_cutoff_method if enforce else "legacy",
        "Direction Comparison Type": "One-sided upper cutoff (<= passes)",
        "MAD Scaling Method": "Raw MAD",
        "Direction Cutoff Type": "One-sided upper cutoff",
        "Direction Comparison Operator": "<=",
        "Direction Baseline": cfg.direction_reference,
        "Active Direction Scoring Method": cfg.direction_cutoff_method if enforce else "legacy",
        "Legacy Direction Threshold": cfg.direction_threshold_degrees,
        "Dynamic Direction Enabled": cfg.dynamic_enabled,
        "Dynamic Direction Used For Aggregation": enforce,
        "Save Cutoff Analysis": cfg.direction_save_cutoff_analysis,
        "Direction Vector Reference": config.get("direction-reference", ROUND_START_GLOBAL),
        "Direction Aggregation Method": "Median" if multi else "Single reference",
        "Trusted Self Comparison": "Excluded" if multi else "Primary self-angle is zero",
        "Expected Trusted Comparisons Per Head": h - 1 if multi else None,
        "Expected Comparisons Per Regular Client": h if multi else 1,
        "Expected Unique Trusted Pairs": pairs if multi else None,
        "Expected Total Unique Direction Comparisons": pairs + regular * h if multi else total - 1,
    }
    for label, attack in (("Label Flipping", "label_flip"), ("Backdoor", "backdoor"),
                          ("Model Replacement", "model_replacement")):
        rows[f"{label} Client IDs"] = ", ".join(cid for cid in fake if classes[cid]["attack_type"] == attack) or "None"
    if not multi:
        rows["Fake client count"] = len(fake)  # Phase 1 configuration key
    for cid in ids:
        rows[f"Ground Truth for {cid}"] = classes[cid]["ground_truth"]
        rows[f"Assigned attack for {cid}"] = classes[cid]["attack_type"] or ("None" if multi else "None (clean)")
    return rows


def group_comparisons(stats):
    """Differences of group statistics on valid client medians, in degrees."""
    trusted, benign, fake = (stats[g] for g in GROUPS)
    reference = trusted["median_angle"]
    spread = trusted["std_angle"]

    def difference(x, y):
        return x - y if x is not None and y is not None else None

    values = {
        "fake_minus_benign_mean_angle": difference(fake["mean_angle"], benign["mean_angle"]),
        "fake_minus_benign_median_angle": difference(fake["median_angle"], benign["median_angle"]),
        "maximum_benign_minus_trusted_median": difference(benign["maximum_angle"], reference),
        "minimum_fake_minus_trusted_median": difference(fake["minimum_angle"], reference),
        "separation_gap": difference(fake["minimum_angle"], benign["maximum_angle"]),
    }
    for group, data in (("benign", benign), ("fake", fake)):
        delta = difference(data["median_angle"], reference)
        values[f"{group}_minus_trusted_median_angle"] = delta
        values[f"absolute_{group}_minus_trusted_median_angle"] = abs(delta) if delta is not None else None
        std = data["std_angle"]
        ratio_valid = bool(spread) if std is not None else None
        values[f"{group}_std_ratio_valid"] = ratio_valid
        values[f"{group}_std_ratio"] = std / spread if ratio_valid else None
    return values


def complete_direction_report(record, classes, previous=None):
    """Attach simulated identities and summarize valid client medians, once per completed round."""
    clients = record["clients"]
    for cid, client in clients.items():
        client.update(classes[cid])
    if record["direction_measurement_mode"] != MULTI_HEAD:
        return
    counts = Counter()
    samples = {group: [] for group in GROUPS}
    for client in clients.values():
        group = client["ground_truth"]
        counts[group] += 1
        measurement = client["multi_head_direction"]
        if measurement["valid"]:
            samples[group].append(measurement["median_angle"])
    valid = sum(map(len, samples.values()))
    stats = {group: angle_statistics(values) for group, values in samples.items()}
    reference = stats["Trusted"]["median_angle"]
    for client in clients.values():
        measurement = client["multi_head_direction"]
        delta = measurement["median_angle"] - reference if measurement["valid"] else None
        measurement.update(trusted_group_median=reference, signed_deviation=delta,
                           absolute_deviation=abs(delta) if delta is not None else None)
    record["direction_summary"] = {
        "total": len(clients), "counts": {g: counts[g] for g in GROUPS},
        "valid_counts": {g: len(samples[g]) for g in GROUPS},
        "valid_count": valid, "invalid_count": len(clients) - valid, "groups": stats,
        **group_comparisons(stats),
    }
    if "dynamic_direction" in record:
        complete_dynamic_report(record, previous)


def client_direction_summary(observations):
    """Summarize one client's completed replies, including invalid and rejected updates."""
    valid = [row for row in observations if row["valid"]]
    angles = angle_statistics([row["median_angle"] for row in valid])
    deviations = [row["signed_deviation"] for row in valid]
    absolute = [abs(value) for value in deviations]
    selected = sum(row["selected"] for row in observations)
    total = len(observations)
    return {
        "participating": total, "valid": len(valid), "invalid": total - len(valid), **angles,
        "mean_signed": float(np.mean(deviations)) if valid else None,
        "mean_absolute": float(np.mean(absolute)) if valid else None,
        "max_absolute": max(absolute, default=None),
        "above": sum(value > 0 for value in deviations),
        "below": sum(value < 0 for value in deviations),
        **{name + "_failures": sum(row[name + ".score"] == 0 for row in observations)
           for name in DEFENSES},
        "selected": selected, "rejected": total - selected,
        "selection_percentage": selected / total if total else None,
    }


def log_multi_head_direction(logger, record):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rnd = record["round"]
    if "dynamic_direction" in record:
        log_dynamic_direction(logger, record)
    ids = sorted(record["clients"], key=client_number)
    trusted = record["trusted_client_ids"]
    tag = "detection/multi_head_direction"
    fields = ("median_angle", "mean_angle", "minimum_angle", "maximum_angle", "std_angle", "valid_comparisons",
              "angular_range", "signed_deviation", "absolute_deviation")
    rows = []
    for cid in ids:
        measurement = record["clients"][cid]["multi_head_direction"]
        logger.client_event(cid, tag, rnd, {k: measurement[k] for k in fields if measurement[k] is not None})
        rows.append([measurement["angles_to_trusted"][head] for head in trusted])
    for group, stats in record["direction_summary"]["groups"].items():
        for field in ("median_angle", "std_angle"):
            if stats[field] is not None:
                logger.scalar(f"{tag}/groups/{group.lower()}/{field}", stats[field], rnd)

    data = np.ma.masked_invalid(np.asarray(rows, dtype=np.float64))
    figure = Figure(figsize=(max(7, len(trusted) * 1.2), max(4, len(ids) * .4 + 1.5)), layout="constrained")
    FigureCanvasAgg(figure)
    try:
        ax = figure.subplots()
        image = ax.imshow(data, cmap="viridis", vmin=0, vmax=180, aspect="auto")
        ax.set_facecolor("#e4e7eb")
        ax.set(xticks=range(len(trusted)), xticklabels=trusted, yticks=range(len(ids)), yticklabels=ids,
               xlabel="Trusted reference", title=f"Round {rnd} · Update angles (degrees)")
        for i, j in zip(*np.where(~np.ma.getmaskarray(data)), strict=True):
            angle = data[i, j]
            ax.text(j, i, f"{angle:.2f}", ha="center", va="center", color="black" if angle > 100 else "white")
        figure.colorbar(image, ax=ax, label="Degrees")
        path = logger.run_dir / "defense" / f"round_{rnd:03d}_direction.png"
        _publish(path, lambda stream: figure.savefig(stream, format="png", dpi=130))
        logger.figure(f"{tag}/heatmap", figure, step=rnd)
    finally:
        figure.clear()
