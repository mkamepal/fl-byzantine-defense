"""Four-component round analysis; original model replies remain aggregation inputs."""

import logging

from .defense_config import ALL_CLIENT_MEAN, ENFORCE, MULTI_HEAD, DefenseConfig
from .direction import measure_direction, measure_multi_head_direction, trusted_pairs
from .dynamic_direction import detect_direction_methods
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
        if cfg.dynamic_enabled:
            cutoff, dynamic = detect_direction_methods(
                multi, trusted, cfg.direction_cutoff_method, cfg.multipliers, cfg.direction_min_spread_degrees)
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
        scores = {name: {cid: v["score"] for cid, v in values.items()} for name, values in components.items()}
        trust = combine_scores(scores, cfg.weights, cfg.trust_threshold)
        record = {"round": clustering.round_id, "head_client": head,
                  "trusted_head_count": len(trusted), "trusted_client_ids": trusted,
                  "direction_measurement_mode": cfg.direction_measurement_mode,
                  "direction_detection_mode": cfg.direction_detection_mode,
                  "direction_reference": cfg.direction_reference,
                  "validation_source": self.evaluator.source,
                  "clients": {cid: {**trust[cid], **{name: values[cid] for name, values in components.items()}}
                              for cid in ids}}
        if multi is not None:
            record["trusted_pairs"] = trusted_pairs(multi, trusted)
            for cid, measurement in multi.items():
                record["clients"][cid]["multi_head_direction"] = measurement
        if cfg.dynamic_enabled:
            record["dynamic_direction"] = {
                **cutoff, "method": cfg.direction_cutoff_method, "mode": cfg.direction_detection_mode,
                "save_cutoff_analysis": cfg.direction_save_cutoff_analysis,
            }
            record["trust_policy"] = {"weights": cfg.weights, "threshold": cfg.trust_threshold}
            self._apply_dynamic_scores(record, dynamic)
        if not any(v["selected"] for v in record["clients"].values()):
            raise ValueError("Combined trust selected no clients; aggregation aborted")
        return record

    def _apply_dynamic_scores(self, record, methods):
        cfg = self.config
        enforce = cfg.direction_detection_mode == ENFORCE
        dynamic = methods[cfg.direction_cutoff_method]
        attach_method_trust(record["clients"], methods, record["trust_policy"])
        alternative = {cid: client["direction_methods"][cfg.direction_cutoff_method]
                       for cid, client in record["clients"].items()}
        if not enforce and not any(row["selected"] for row in alternative.values()):
            logging.getLogger("flwr").warning("Round %s shadow selection is empty", record["round"])
        for cid, client in record["clients"].items():
            legacy = client["direction"]["score"]
            row = dynamic[cid]
            active = row["score"] if enforce else legacy
            # An excluded update has no dynamic trust score. Its selection is explicitly false.
            other = alternative[cid]
            client.update(
                legacy_direction_score=legacy, dynamic_direction_score=row["score"], active_direction_score=active,
                legacy_direction_decision="Pass" if legacy else "Suspicious",
                dynamic_direction=row, dynamic_eligible=row["valid"],
                legacy_trust_score=client["trust_score"], legacy_selected=client["selected"],
                dynamic_trust_score=other["trust_score"], dynamic_selected=other["selected"],
                direction_decision_changed=(legacy != row["score"]) if row["valid"] else None,
                final_selection_changed=client["selected"] != other["selected"],
            )
            client["multi_head_direction"]["decision_status"] = row["decision"]
            client["direction"]["score"] = active
            if enforce:
                client.update(trust_score=other["trust_score"], selected=other["selected"])
            client.update(active_trust_score=client["trust_score"], actual_selected=client["selected"])


def direction_trust_options(clients, policy):
    """Cache the two possible trust outcomes for each eligible scalar row."""
    eligible = [cid for cid, c in clients.items() if c["multi_head_direction"]["valid"]]
    fixed = {name: {cid: clients[cid][name]["score"] for cid in eligible}
             for name in ("clustering", "magnitude", "validation")}
    return {bit: combine_scores({**fixed, "direction": dict.fromkeys(eligible, bit)},
                                policy["weights"], policy["threshold"]) for bit in (0, 1)}


def attach_method_trust(clients, methods, policy):
    """Project each method onto the unchanged trust policy, without any labels."""
    options = direction_trust_options(clients, policy)
    for cid, client in clients.items():
        outcomes = {}
        for method, decisions in methods.items():
            row = decisions[cid]
            trust = options[row["score"]][cid] if row["valid"] else {"selected": False, "trust_score": None}
            outcomes[method] = {**row, **trust}
        client["direction_methods"] = outcomes
