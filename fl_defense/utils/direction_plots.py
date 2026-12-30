"""Server-side figures derived solely from completed multi-head reports."""

from contextlib import contextmanager

import numpy as np

from fl_defense.detection.defense_config import BASELINE, PAIRWISE, WITHIN, COMBINED
from fl_defense.detection.parameters import client_number
from fl_defense.utils.direction_evaluation import METHOD_LABELS, MULTIPLIERS, SPREADS, pooled_report
from fl_defense.utils.direction_reporting import GROUPS
from fl_defense.utils.weight_archive import _publish, save_json


COLORS = {"Trusted": "#1967B3", "Benign": "#16804A", "Fake": "#C53535"}


METHOD_COLORS = {"legacy": "#6B7280", BASELINE: "#B65B09", PAIRWISE: "#7652BB",
                 WITHIN: "#00868B", COMBINED: "#171717"}


def log_direction_history(logger, completed_rounds):
    """Publish each experiment-wide figure once, using the existing server writer."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    rounds = sorted(completed_rounds)
    records = [completed_rounds[r] for r in rounds]
    if not records or "direction_summary" not in records[0]:
        return
    groups = [record["direction_summary"]["groups"] for record in records]
    clients = sorted(set().union(*(record["clients"] for record in records)), key=client_number)

    def publish(figure, name):
        prefix = "dynamic_direction/plots" if name.startswith("dynamic_") else "multi_head_direction"
        path = logger.run_dir / "defense" / f"direction_{name}.png"
        _publish(path, lambda stream: figure.savefig(stream, format="png", dpi=130))
        logger.figure(f"detection/{prefix}/{name.removeprefix('dynamic_')}", figure, step=rounds[-1])

    @contextmanager
    def chart(name, title, *, box=False, individual=False):
        height = max(5, 1 + .25 * len(clients)) if individual else 5
        figure = Figure(figsize=(10, height), layout="constrained")
        FigureCanvasAgg(figure)
        try:
            ax = figure.subplots()
            ax.set(title=title, ylabel="Degrees", axisbelow=True)
            ax.grid(axis="y", color="#E2E7EE")
            ax.spines[["right", "top"]].set_visible(False)
            if not box:
                ax.set_xlabel("Completed round")
                if len(rounds) <= 12:
                    ax.set_xticks(rounds)
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            yield ax
            if not box:
                handles, labels = ax.get_legend_handles_labels()
                if not handles:
                    return
                ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1, .5), frameon=False)
            publish(figure, name)
        finally:
            figure.clear()

    def line(ax, values, group, label, index=0):
        # Missing replies or invalid measurements interrupt the line.
        y = np.asarray(values, dtype=np.float64)
        if np.isfinite(y).any():
            markers = "os^DvP<>Xh"
            styles = ("-", "--", "-.", ":")
            ax.plot(rounds, y, color=COLORS[group], marker=markers[index % len(markers)],
                    linestyle=styles[index % len(styles)], markersize=5, linewidth=1.5, label=label)

    for name, title, field in (
        ("group_medians", "Median of client median angles", "median_angle"),
        ("group_std", "Population standard deviation of client median angles", "std_angle"),
    ):
        with chart(name, title) as ax:
            for index, group in enumerate(GROUPS):
                line(ax, [stats[group][field] for stats in groups], group, group, index)

    samples = {group: [] for group in GROUPS}
    series = {}
    for cid in clients:
        observations = [record["clients"].get(cid) for record in records]
        group = next(row["ground_truth"] for row in observations if row)
        measurements = [row["multi_head_direction"] if row else {} for row in observations]
        series[cid] = group, measurements
        samples[group].extend(row["median_angle"] for row in measurements if row.get("valid"))

    for name, title, field in (
        ("client_medians", "Median update angle by client", "median_angle"),
        ("signed_deviations", "Client median angle minus trusted group median", "signed_deviation"),
    ):
        with chart(name, title, individual=True) as ax:
            if field == "signed_deviation":
                ax.axhline(0, color="#778090", linewidth=1)
            for index, (cid, (group, measurements)) in enumerate(series.items()):
                line(ax, [row.get(field) for row in measurements], group, f"{cid} ({group})", index)

    with chart("boxplots", "Client median angles across completed rounds", box=True) as ax:
        available = [g for g in GROUPS if samples[g]]
        boxes = ax.boxplot([samples[g] for g in available], patch_artist=True, widths=.48,
                           medianprops={"color": "#172233", "linewidth": 2})
        for group, patch in zip(available, boxes["boxes"], strict=True):
            patch.set(facecolor=COLORS[group], alpha=.72)
        ax.set_xticks(range(1, len(available) + 1), [f"{g}\n{len(samples[g])} observations" for g in available])

    with chart("extremes", "Extreme client median angles by group") as ax:
        line(ax, [s["Benign"]["maximum_angle"] for s in groups], "Benign", "Maximum benign")
        line(ax, [s["Fake"]["minimum_angle"] for s in groups], "Fake", "Minimum fake", 1)

    if "dynamic_direction" not in records[0]:
        return
    pooled = pooled_report(records)
    save_json(logger.run_dir / "defense" / "direction_analysis.json", pooled)
    stats = [r["dynamic_direction"] for r in records]

    def method_line(ax, method, values, label, x=rounds):
        y = np.asarray(values, dtype=float)
        if np.isfinite(y).any():
            index = list(METHOD_COLORS).index(method)
            ax.plot(x, y, color=METHOD_COLORS[method], label=label, marker="os^Dv"[index],
                    markersize=4, markevery=max(1, len(x)//16), linestyle=("--", "-", "-.", ":", "--")[index])

    def cutoff_line(ax):
        ax.plot(rounds, [s["dynamic_cutoff"] for s in stats], "k--", marker=".", label="Dynamic cutoff")

    with chart("dynamic_cutoff", "Direction cutoffs by round") as ax:
        ax.plot(rounds, [r["clients"][r["head_client"]]["direction"]["threshold_degrees"] for r in records],
                color="gray", linestyle="--", marker=".", label="Legacy single-head cutoff")
        cutoff_line(ax)
    with chart("dynamic_groups", "Group medians and configured cutoff") as ax:
        for index, group in enumerate(GROUPS):
            line(ax, [s[group]["median_angle"] for s in groups], group, group, index)
        cutoff_line(ax)
    with chart("dynamic_extremes", "Regular-client extremes and trusted MAD cutoff") as ax:
        line(ax, [s["Benign"]["maximum_angle"] for s in groups], "Benign", "Maximum benign")
        line(ax, [s["Fake"]["minimum_angle"] for s in groups], "Fake", "Minimum fake", 1)
        for method, label in METHOD_LABELS.items():
            method_line(ax, method, [s["methods"][method]["dynamic_cutoff"] for s in stats], label)
    with chart("dynamic_spread", "Trusted angular variability") as ax:
        ax.plot(rounds, [s["effective_spread"] for s in stats], color="#8554A3", marker="s",
                linewidth=3, label="Effective spread")
        line(ax, [s["raw_mad"] for s in stats], "Trusted", "Raw MAD", 2)
    with chart("dynamic_clients", "Individual medians and trusted MAD cutoff", individual=True) as ax:
        for index, (cid, (group, observations)) in enumerate(series.items()):
            line(ax, [row.get("median_angle") for row in observations], group, f"{cid} ({group})", index)
        cutoff_line(ax)

    with chart("dynamic_mad_components", "Trusted angular variability by estimator") as ax:
        for method, field, label in ((BASELINE, "mad_between", "Between MAD"),
                                     (WITHIN, "mad_within", "Within MAD"), (COMBINED, "combined_mad", "Combined MAD")):
            method_line(ax, method, [s[field] for s in stats], label)
    for field, title in (("angular_margin", "Angular margin"), ("dynamic_cutoff", "Direction cutoff")):
        with chart("dynamic_comparison_" + field, title + " by method") as ax:
            for method in (BASELINE, COMBINED):
                method_line(ax, method, [s["methods"][method][field] for s in stats], METHOD_LABELS[method])
    with chart("dynamic_normalized", "Signed deviation in units of combined MAD", individual=True) as ax:
        ax.set_ylabel("Normalized deviation")
        for index, (cid, (group, _)) in enumerate(series.items()):
            values = [r["clients"][cid]["direction_methods"][COMBINED]["normalized_deviation"]
                      if cid in r["clients"] else None for r in records]
            line(ax, values, group, cid, index)

    evaluations = [{row["method"]: row for row in r["direction_evaluation"].values()} for r in records]
    labels = {"legacy": "Legacy", **METHOD_LABELS}
    for metric, name in (("fpr", "False positive rate"), ("recall", "Recall")):
        with chart("dynamic_methods_" + metric, name + " by direction method") as ax:
            ax.set_ylabel(name)
            ax.set_ylim(-.04, 1.04)
            for method, label in labels.items():
                method_line(ax, method, [e[label + " Direction"][metric] for e in evaluations], label)

    sensitivity = pooled["cutoff_sensitivity"]
    if sensitivity:
        floor = stats[0]["methods"][BASELINE]["minimum_spread"]
        for key, label in (("fpr", "False positive rate"), ("f1", "F1 score")):
            with chart("dynamic_multiplier_" + key, "Pooled direction " + label.lower() + " by multiplier") as ax:
                ax.set(xlabel="Multiplier", ylabel=label, ylim=(-.04, 1.04))
                ax.set_xticks(range(1, 9))
                for method, title in METHOD_LABELS.items():
                    points = sorted((p["multiplier"], p[key]) for p in sensitivity if p["cutoff_method"] == method
                                    and (method != BASELINE or p["minimum_spread"] == floor))
                    if points:
                        x, y = zip(*points, strict=True)
                        method_line(ax, method, y, title if method != BASELINE else f"{title} ({floor:g}° floor)", x)

    @contextmanager
    def panel(name, size):
        figure = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(figure)
        try:
            yield figure
            publish(figure, name)
        finally:
            figure.clear()

    totals = {row["method"]: row for row in pooled["direction_evaluation"]}
    for label, name in (("Direction", "direction"), ("Combined Defense", "combined")):
        methods = [f"{kind} {label}" for kind in labels.values()]
        maximum = max(totals[m][key] for m in methods for key in ("tn", "fp", "fn", "tp"))
        with panel(f"dynamic_{name}_confusion", (13, 8)) as figure:
            figure.suptitle("Regular clients across completed rounds")
            axes = figure.subplots(2, 3).ravel()
            axes[-1].remove()
            for ax, method, color in zip(axes[:-1], methods, METHOD_COLORS.values(), strict=True):
                row = totals[method]
                matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
                ax.imshow(matrix, vmin=0, vmax=max(maximum, 1), cmap="Blues")
                ax.set_title(f"{method}\n{row['valid_count']} valid, {row['invalid_count']} invalid", color=color)
                ax.set(
                       xticks=[0, 1], xticklabels=["Pass", "Flag"], yticks=[0, 1],
                       yticklabels=["Benign", "Fake"], ylabel="Assignment", xlabel="Decision")
                for (i, j), count in np.ndenumerate(matrix):
                    key = (("TN", "FP"), ("FN", "TP"))[i][j]
                    ax.text(j, i, f"{key}\n{count}", ha="center", va="center", fontsize=16,
                            color="white" if count > maximum / 2 else "black")

    grid = {(row["multiplier"], row["minimum_spread"]): row for row in sensitivity if row["cutoff_method"] == BASELINE}
    for key, label in (("fpr", "False positive rate"), ("recall", "Recall"), ("f1", "F1 score")):
        if not grid:
            break
        data = np.array([[grid[m, s][key] for s in SPREADS] for m in MULTIPLIERS], dtype=float)
        if not np.isfinite(data).any():
            continue
        with panel(f"dynamic_sensitivity_{key}", (9, 6)) as figure:
            ax = figure.subplots()
            image = ax.imshow(np.ma.masked_invalid(data), cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set(title=f"Previous Phase 3 • {label} across completed rounds", xlabel="Minimum spread (degrees)",
                   ylabel="MAD multiplier", xticks=range(len(SPREADS)), xticklabels=SPREADS,
                   yticks=range(len(MULTIPLIERS)), yticklabels=MULTIPLIERS)
            for (i, j), value in np.ndenumerate(data):
                if np.isfinite(value):
                    ax.text(j, i, f"{value:.1%}", ha="center", va="center",
                            color="black" if value > .55 else "white")
            figure.colorbar(image, ax=ax)
