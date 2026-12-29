"""Float64, unnormalized trainable vectors for direction and magnitude."""

import numpy as np

from .parameters import client_number, schema_json, validate_weights


def aligned_matrix(vectors, head_client):
    ids = sorted(vectors, key=client_number)
    if head_client not in ids:
        raise ValueError(f"Trusted reference {head_client} is absent")
    rows = [np.asarray(vectors[cid], dtype=np.float64) for cid in ids]
    if any(row.ndim != 1 or row.size == 0 or row.shape != rows[0].shape for row in rows):
        raise ValueError("Mismatched vector dimensions")
    matrix = np.stack(rows)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite defense vectors")
    return ids, matrix, ids.index(head_client)


def model_vectors(clients, reference, schema):
    """Return W_i-mean(W_j) and W_i-W_t, each keyed by stable client ID.

    Compute the all-client mean before selection, in float64. Linearity permits
    flattening trainable tensors before taking this unweighted mean; buffers
    never enter either measurement. Clustering retains its existing float32 path.
    """
    residuals, updates, _ = model_vectors_with_angles(clients, reference, schema)
    return residuals, updates


def model_vectors_with_angles(clients, reference, schema, *, include_residuals=True):
    """Also compare each submitted model directly with this round's starting weights."""
    expected = schema_json(schema)

    def flatten(weights):
        validate_weights(weights, schema)
        pieces = [np.asarray(weights[i], dtype=np.float64).reshape(-1)
                  for i, p in enumerate(schema) if p.trainable]
        if not pieces:
            raise ValueError("No trainable parameters")
        return np.concatenate(pieces)

    baseline = flatten(reference)
    baseline_norm = np.linalg.norm(baseline)
    global_unit = baseline / baseline_norm if baseline_norm else None
    ids = sorted(clients, key=client_number)
    if not ids:
        raise ValueError("No participating client models")
    matrix = np.empty((len(ids), baseline.size), dtype=np.float64)
    angles = {}
    for i, cid in enumerate(ids):
        weights, received = clients[cid]
        if received != expected:
            raise ValueError(f"Parameter names/order/schema mismatch for {cid}")
        matrix[i] = flatten(weights)
        norm = np.linalg.norm(matrix[i])
        if global_unit is None or norm == 0:
            angles[cid] = None  # A zero model has no geometric direction.
        else:
            # The half-angle identity retains precision for nearly aligned models.
            unit = matrix[i] / norm
            angle = 2 * np.arctan2(np.linalg.norm(unit - global_unit), np.linalg.norm(unit + global_unit))
            angles[cid] = float(np.degrees(angle))
    residuals = {}
    if include_residuals:
        centered = matrix - np.mean(matrix, axis=0, dtype=np.float64)
        if not np.isfinite(centered).all():
            raise ValueError("Non-finite model residuals")
        residuals = dict(zip(ids, centered, strict=True))
    # This private buffer owns the flattened copies, never the received weights.
    matrix -= baseline
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite model differences")
    return residuals, dict(zip(ids, matrix, strict=True)), angles
