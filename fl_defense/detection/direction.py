"""Head-relative angles of global model updates or legacy all-client-mean residuals."""

import numpy as np

from .defense_config import finite_range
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
