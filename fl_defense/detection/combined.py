"""Four-component round analysis; original model replies remain aggregation inputs."""

from .defense_config import ALL_CLIENT_MEAN, MULTI_HEAD, DefenseConfig
from .direction import measure_direction, measure_multi_head_direction, trusted_pairs
from .parameters import client_number
from .magnitude import measure_magnitude
from .trust_score import combine_scores
from .validation import score_validation
from .vectors import model_vectors_with_angles


class CombinedDefense:
    def __init__(self, evaluator, config=None):
        self.evaluator = evaluator
        self.config = config or DefenseConfig()

    def analyze(self, clients, clustering, reference, schema, trusted_client_ids=None):
        ids = clustering.client_ids
        if set(ids) != set(clients) or len(ids) != len(clients):
            raise ValueError("Clustering and model client IDs are misaligned")
        head = clustering.effective_config["head_client"]
        cfg = self.config
        trusted = sorted(trusted_client_ids if trusted_client_ids is not None else [head], key=client_number)
        if head not in trusted:
            raise ValueError(f"Primary reference {head} is outside the trusted group")
        residuals, updates, model_angles = model_vectors_with_angles(
            clients, reference, schema, include_residuals=cfg.direction_reference == ALL_CLIENT_MEAN)
        multi = None
        if cfg.direction_measurement_mode == MULTI_HEAD:
            multi = measure_multi_head_direction(updates, trusted, cfg.direction_epsilon)
        direction_vectors = residuals if cfg.direction_reference == ALL_CLIENT_MEAN else updates
        direction = measure_direction(direction_vectors, head, cfg.direction_threshold_degrees, cfg.direction_epsilon)
        for cid in ids:
            direction[cid]["model_to_global_angle"] = model_angles[cid]
        magnitude = measure_magnitude(updates, head, cfg.magnitude_threshold,
                                      cfg.magnitude_boundary_rtol, cfg.magnitude_boundary_atol)
        validation = score_validation(self.evaluator.evaluate(clients, head), head,
                                      accuracy_tolerance=cfg.validation_accuracy_tolerance)
        fields = (clustering.labels, clustering.membership_strengths, clustering.pca_coordinates,
                  clustering.head_distances, clustering.clustering_scores)
        if any(len(values) != len(ids) for values in fields):
            raise ValueError("Clustering result dimensions are misaligned")
        clusters = {cid: {"label": clustering.labels[i], "membership_strength": clustering.membership_strengths[i],
                          "pca_coordinates": clustering.pca_coordinates[i], "head_distance": clustering.head_distances[i],
                          "noise_distance_threshold": clustering.effective_config["noise_distance_threshold"],
                          "score": clustering.clustering_scores[i]} for i, cid in enumerate(ids)}
        components = {"clustering": clusters, "direction": direction, "magnitude": magnitude, "validation": validation}
        trust = combine_scores({name: {cid: v["score"] for cid, v in values.items()}
                                for name, values in components.items()}, cfg.weights, cfg.trust_threshold)
        if not any(v["selected"] for v in trust.values()):
            raise ValueError("Combined trust selected no clients; aggregation aborted")
        record = {"round": clustering.round_id, "head_client": head,
                  "trusted_head_count": len(trusted), "trusted_client_ids": trusted,
                  "direction_measurement_mode": cfg.direction_measurement_mode,
                  "direction_reference": cfg.direction_reference,
                  "validation_source": self.evaluator.source,
                  "clients": {cid: {**trust[cid], **{name: values[cid] for name, values in components.items()}}
                              for cid in ids}}
        if multi is not None:
            record["trusted_pairs"] = trusted_pairs(multi, trusted)
            for cid, measurement in multi.items():
                record["clients"][cid]["multi_head_direction"] = measurement
        return record
