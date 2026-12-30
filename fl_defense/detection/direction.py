"""Head-relative angles of global model updates or legacy all-client-mean residuals."""

from itertools import combinations

import numpy as np

from fl_defense.data.client_identity import client_role
from .defense_config import finite_range
from .parameters import client_number
from .vectors import aligned_matrix


def measure_direction(vectors, head_client="client_0", threshold_degrees=90.0, epsilon=1e-12):
    """Compare direction vectors with the head using epsilon-stabilized cosine.

    Vectors may be round-start global-relative updates or legacy mean residuals.
    Zero vectors have cosine zero by convention; the head angle is always zero.
    """
    finite_range("direction threshold", threshold_degrees, 0, 180)
    finite_range("direction epsilon", epsilon, 0, float("inf"))
    if epsilon == 0:
        raise ValueError("Direction epsilon must be positive")
    ids, matrix, head = aligned_matrix(vectors, head_client)
    norms = np.linalg.norm(matrix, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        cosine = (matrix @ matrix[head]) / (norms * norms[head] + epsilon)
    if not np.isfinite(norms).all() or not np.isfinite(cosine).all():
        raise ValueError("Non-finite direction measurement")
    cosine = np.clip(cosine, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))
    angles[head] = 0.0
    return {cid: {"angle": float(angles[i]), "cosine_similarity": float(cosine[i]), "threshold_degrees": threshold_degrees,
                  "vector_norm": float(norms[i]), "head_vector_norm": float(norms[head]),
                  "zero_vector": bool(norms[i] == 0), "head_zero_vector": bool(norms[head] == 0),
                  "score": int(angles[i] < threshold_degrees)} for i, cid in enumerate(ids)}


def angle_statistics(values):
    """Descriptive statistics for a collection of defined angles in degrees."""
    if not len(values):
        return dict.fromkeys(("minimum_angle", "maximum_angle", "mean_angle", "median_angle",
                              "std_angle", "angular_range"))
    values = np.asarray(values, dtype=np.float64)
    span = float(np.ptp(values))
    # A rounded mean of identical floats can otherwise produce a tiny nonzero
    # denominator in the group spread ratios.
    return {"minimum_angle": float(values.min()), "maximum_angle": float(values.max()),
            "mean_angle": float(values.mean()), "median_angle": float(np.median(values)),
            "std_angle": float(values.std(ddof=0)) if span else 0.0, "angular_range": span}


def measure_multi_head_direction(vectors, trusted_client_ids, epsilon=1e-12):
    """Compare trainable updates to the trusted prefix, without a scoring rule."""
    finite_range("direction epsilon", epsilon, 0, float("inf"))
    if epsilon == 0:
        raise ValueError("Direction epsilon must be positive")
    trusted = sorted(trusted_client_ids, key=client_number)
    count = len(trusted)
    if count < 2 or len(set(trusted)) != count:
        raise ValueError("multi_head_median requires at least two distinct trusted clients")
    missing = [cid for cid in trusted if cid not in vectors]
    if missing:
        raise ValueError(f"Missing trusted clients: {', '.join(missing)}")
    ids = sorted(vectors, key=client_number)
    if any(client_role(client_number(cid), count) != "trusted_head" for cid in trusted):
        raise ValueError("Trusted IDs must match the configured partition prefix")

    rows = [np.asarray(vectors[cid], dtype=np.float64) for cid in ids]
    for cid, row in zip(ids, rows, strict=True):
        if row.ndim != 1 or not row.size or row.shape != rows[0].shape:
            raise ValueError(f"Mismatched vector dimensions for {cid}")
        if not np.isfinite(row).all():
            raise ValueError(f"Non-finite update for {cid}")
    norms = np.array([np.linalg.norm(row) for row in rows])
    if not np.isfinite(norms).all():
        raise ValueError("Non-finite update norm")
    valid = norms > epsilon
    invalid_heads = [cid for i, cid in enumerate(trusted) if not valid[i]]
    if invalid_heads:
        raise ValueError(f"Zero or near-zero trusted update (norm <= {epsilon}): {', '.join(invalid_heads)}")

    # Only stack the H references. Reuse the upper triangle for the reverse comparisons.
    references = np.stack(rows[:count])
    dots = np.zeros((len(ids), count), dtype=np.float64)
    for i, row in enumerate(rows):
        if i < count:
            dots[i, :i] = dots[:i, i]
            dots[i, i + 1:] = references[i + 1:] @ row
        elif valid[i]:
            dots[i] = references @ row
    defined = np.broadcast_to(valid[:, None], dots.shape).copy()
    np.fill_diagonal(defined, False)
    cosine = np.zeros_like(dots)
    np.divide(dots, norms[:, None] * norms[:count], out=cosine, where=defined)
    if not np.isfinite(dots).all() or not np.isfinite(cosine).all():
        raise ValueError("Non-finite trusted comparison")
    np.clip(cosine, -1., 1., out=cosine)
    # Parallel updates can round just below 1 even when one is an exact
    # positive multiple of the other. Never round a merely small angle to zero.
    for i, j in zip(*np.where(defined & (cosine < 1) & (cosine > 1 - 1e-10)), strict=True):
        if i < j:
            continue
        pivot = np.argmax(np.abs(rows[j]))
        scale = rows[i][pivot] / rows[j][pivot]
        if scale > 0 and np.array_equal(rows[i], scale * rows[j]):
            cosine[i, j] = 1.0
            if i < count:
                cosine[j, i] = 1.0
    angles = np.empty_like(cosine)
    angles[defined] = np.degrees(np.arccos(cosine[defined]))

    results = {}
    for i, cid in enumerate(ids):
        values = angles[i, defined[i]]
        results[cid] = {
            "client_id": cid, "role": client_role(client_number(cid), count),
            "update_norm": float(norms[i]), "zero_or_near_zero": not valid[i],
            "valid": bool(valid[i]), "invalid_reason": None if valid[i] else f"Update norm <= epsilon ({epsilon})",
            "valid_comparisons": int(values.size), **angle_statistics(values),
            "decision_status": "Not evaluated",
        }
        for name, matrix in (("angles_to_trusted", angles), ("cosine_to_trusted", cosine),
                             ("dot_to_trusted", dots)):
            results[cid][name] = {head: float(matrix[i, j]) if defined[i, j] else None
                                  for j, head in enumerate(trusted)}
        distances = results[cid]["angles_to_trusted"]
        # Trusted IDs are numerically ordered, so the first ID wins ties.
        heads = [head for head in trusted if distances[head] is not None]
        results[cid]["nearest_trusted_client_id"] = min(heads, key=distances.get, default=None)
        results[cid]["farthest_trusted_client_id"] = max(heads, key=distances.get, default=None)
    return results


def trusted_pairs(measurements, trusted_ids):
    """Project the already measured upper triangle into unique pair records."""
    pairs = []
    for a, b in combinations(sorted(trusted_ids, key=client_number), 2):
        left, right = measurements[a], measurements[b]
        pairs.append({"client_a": a, "client_b": b, "norm_a": left["update_norm"],
                      "norm_b": right["update_norm"], "dot_product": left["dot_to_trusted"][b],
                      "cosine_similarity": left["cosine_to_trusted"][b], "angle": left["angles_to_trusted"][b],
                      "valid": True, "invalid_reason": None})
    return pairs
