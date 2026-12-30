"""One-sided raw-MAD scoring on Phase 2 scalar measurements only."""

from itertools import combinations
import logging
import math

import numpy as np

from .defense_config import BASELINE, COMBINED, PAIRWISE, WITHIN, finite_range
from .parameters import client_number


def calculate_trusted_direction_statistics(measurements, trusted_client_ids):
    """Use one leave-one-out median per authenticated head, including outliers."""
    trusted = sorted(trusted_client_ids, key=client_number)
    if len(trusted) < 3 or len(set(trusted)) != len(trusted):
        raise ValueError("Dynamic direction requires at least three distinct trusted clients")
    medians, within, residuals = {}, {}, {}
    for cid in trusted:
        if cid not in measurements:
            raise ValueError(f"Missing trusted direction measurement for {cid}")
        row = measurements[cid]
        angles = row.get("angles_to_trusted", {})
        if (not row.get("valid") or row.get("valid_comparisons") != len(trusted) - 1
                or set(angles) != set(trusted) or angles[cid] is not None):
            raise ValueError(f"Invalid or incomplete trusted comparisons for {cid}")
        for head in trusted:
            if head != cid:
                finite_range(f"Trusted angle {cid} to {head}", angles[head], 0, 180)
        finite_range(f"Trusted median for {cid}", row.get("median_angle"), 0, 180)
        medians[cid] = row["median_angle"]
        residuals[cid] = {h: abs(value - medians[cid]) if h != cid else None for h, value in angles.items()}
        within[cid] = float(np.median([v for v in residuals[cid].values() if v is not None]))
    pairs = []
    for a, b in combinations(trusted, 2):
        angle = measurements[a]["angles_to_trusted"][b]
        if not math.isclose(angle, measurements[b]["angles_to_trusted"][a], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Asymmetric trusted comparison for {a}, {b}")
        pairs.append(angle)
    pairwise_median = float(np.median(pairs))
    pairwise_mad = float(np.median(np.abs(np.asarray(pairs) - pairwise_median)))
    values = np.asarray(list(medians.values()), dtype=np.float64)
    median = float(np.median(values))
    deviations = np.abs(values - median)
    between = float(np.median(deviations))
    group_within = float(np.median(list(within.values())))
    combined = float(np.hypot(between, group_within))
    return {
        "trusted_count": len(trusted), "valid_trusted_count": len(medians),
        "trusted_angles": medians, "trusted_median": median,
        "trusted_absolute_deviations": dict(zip(trusted, deviations.tolist(), strict=True)),
        "raw_mad": between, "mad_between": between, "mad_within": group_within,
        "within_deviations": residuals, "individual_within_mad": within,
        "pairwise_median": pairwise_median, "mad_pairwise": pairwise_mad, "pair_count": len(pairs),
        "combined_mad": combined, "zero_spread": combined == 0,
        "between_squared": between**2, "within_squared": group_within**2,
        "sum_squared": between**2 + group_within**2,
    }


def calculate_dynamic_direction_cutoff(trusted_median, raw_mad, multiplier, minimum_spread):
    """Pure scalar calculation shared with the reporting-only sensitivity grid."""
    finite_range("Raw MAD", raw_mad, 0, 180)
    finite_range("direction-min-spread-degrees", minimum_spread, 0, 180)
    spread = max(raw_mad, minimum_spread)
    activated = minimum_spread > raw_mad
    return {"raw_mad": raw_mad, "minimum_spread": minimum_spread, "minimum_spread_activated": activated,
            **_cutoff(trusted_median, spread, multiplier, "Minimum Spread" if activated else "MAD")}


def _cutoff(trusted_median, spread, multiplier, source):
    finite_range("Trusted median", trusted_median, 0, 180)
    finite_range("Angular spread", spread, 0, math.inf)
    finite_range("MAD multiplier", multiplier, 0, math.inf)
    if multiplier <= 0:
        raise ValueError("MAD multiplier must be positive")
    margin = multiplier * spread
    cutoff = trusted_median + margin
    if not math.isfinite(cutoff):
        raise ValueError("Dynamic direction cutoff overflow")
    return {
        "trusted_median": trusted_median, "effective_spread": spread, "zero_spread": spread == 0,
        "spread_source": source, "multiplier": multiplier,
        "angular_margin": margin, "unclipped_cutoff": cutoff, "dynamic_cutoff": min(180., cutoff),
        "cutoff_clipped": cutoff > 180,
    }


SPREADS = {PAIRWISE: ("mad_pairwise", "Pairwise MAD"), WITHIN: ("mad_within", "Within MAD"),
           COMBINED: ("combined_mad", "Combined MAD")}


def method_cutoff(stats, method, multiplier, minimum_spread=None):
    """All comparisons share one center. Only the original method uses a floor."""
    if method == BASELINE:
        return calculate_dynamic_direction_cutoff(stats["trusted_median"], stats["mad_between"],
                                                  multiplier, minimum_spread)
    if method not in SPREADS:
        raise ValueError(f"Unknown direction method {method!r}")
    field, name = SPREADS[method]
    return {"minimum_spread": None, "minimum_spread_activated": False,
            **_cutoff(stats["trusted_median"], stats[field], multiplier, name)}


def score_dynamic_direction(measurement, cutoff):
    """A missing geometric direction is an exclusion, never a malicious prediction."""
    if not measurement["valid"]:
        return {"median_angle": None, "signed_deviation": None, "absolute_deviation": None,
                "normalized_deviation": None, "cutoff_excess": None, "distance_to_cutoff": None,
                "valid": False, "invalid_reason": measurement["invalid_reason"],
                "score": None, "decision": "Invalid"}
    angle = measurement["median_angle"]
    finite_range("Client median angle", angle, 0, 180)
    delta = angle - cutoff["trusted_median"]
    excess = angle - cutoff["dynamic_cutoff"]
    spread = cutoff["effective_spread"]
    score = int(angle <= cutoff["dynamic_cutoff"])
    normalized = delta / spread if spread else None
    if normalized is not None and not math.isfinite(normalized):
        raise ValueError("Normalized direction deviation overflow")
    return {"median_angle": angle, "signed_deviation": delta, "absolute_deviation": abs(delta),
            "normalized_deviation": normalized, "cutoff_excess": excess,
            "distance_to_cutoff": -excess, "valid": True, "invalid_reason": None,
            "score": score, "decision": "Pass" if score else "Suspicious"}


def detect_direction_methods(measurements, trusted_client_ids, method, multipliers, minimum_spread):
    """Compute fixed alternatives once from the shared trusted-only statistics."""
    stats = calculate_trusted_direction_statistics(measurements, trusted_client_ids)
    logger = logging.getLogger("flwr")
    points, decisions = {}, {}
    for key, multiplier in multipliers.items():
        point = method_cutoff(stats, key, multiplier, minimum_spread)
        if point["dynamic_cutoff"] == 180:
            logger.warning("%s cutoff reached 180 degrees. All valid directions pass.", key)
        rows = {cid: score_dynamic_direction(row, point) for cid, row in measurements.items()}
        point["trusted_failures"] = [cid for cid in stats["trusted_angles"] if rows[cid]["score"] == 0]
        point["trusted_failure_count"] = len(point["trusted_failures"])
        points[key], decisions[key] = point, rows
    if stats["zero_spread"]:
        logger.warning("No trusted variability. Combined MAD is zero and its cutoff equals the trusted median.")
    selected = points[method]
    # The round zero-spread indicator refers to combined MAD, even if the baseline floor is active.
    return {**selected, **stats, "method": method, "methods": points,
            "invalid_clients": [cid for cid, row in decisions[method].items() if not row["valid"]]}, decisions


def detect_dynamic_direction(measurements, trusted_client_ids, *, multiplier, minimum_spread):
    """Phase 3 API for callers requesting just the original baseline."""
    stats, decisions = detect_direction_methods(measurements, trusted_client_ids, BASELINE,
                                                {BASELINE: multiplier}, minimum_spread)
    return stats, decisions[BASELINE]
