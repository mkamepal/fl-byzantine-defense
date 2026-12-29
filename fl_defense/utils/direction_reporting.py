"""Server-only diagnostics. Ground truth is joined after selection and evaluation."""

from collections import Counter

import numpy as np

from fl_defense.data.client_identity import client_id, is_trusted_client, trusted_ids_from_config
from fl_defense.detection.defense_config import MULTI_HEAD, ROUND_START_GLOBAL, SINGLE_HEAD
from fl_defense.detection.direction import angle_statistics
from fl_defense.detection.parameters import client_number
from fl_defense.utils.defense_confusion import load_run_assignments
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


def complete_direction_report(record, classes):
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
    summary = {"total": len(clients), "counts": {g: counts[g] for g in GROUPS},
               "valid_count": valid, "invalid_count": len(clients) - valid, "groups": stats}
    for field in ("mean_angle", "median_angle"):
        fake, benign = stats["Fake"][field], stats["Benign"][field]
        summary[f"fake_minus_benign_{field}"] = fake - benign if fake is not None and benign is not None else None
    record["direction_summary"] = summary


def log_multi_head_direction(logger, record):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rnd = record["round"]
    ids = sorted(record["clients"], key=client_number)
    trusted = record["trusted_client_ids"]
    tag = "detection/multi_head_direction"
    fields = ("median_angle", "mean_angle", "minimum_angle", "maximum_angle", "std_angle", "valid_comparisons")
    rows = []
    for cid in ids:
        measurement = record["clients"][cid]["multi_head_direction"]
        logger.client_event(cid, tag, rnd, {k: measurement[k] for k in fields if measurement[k] is not None})
        rows.append([measurement["angles_to_trusted"][head] for head in trusted])
    for group, stats in record["direction_summary"]["groups"].items():
        if stats["median_angle"] is not None:
            logger.scalar(f"{tag}/groups/{group.lower()}/median_angle", stats["median_angle"], rnd)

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
