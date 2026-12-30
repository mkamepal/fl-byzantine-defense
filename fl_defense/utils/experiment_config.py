"""Validate run-dependent counts before starting a Flower experiment."""

import math

from fl_defense.detection.clustering import ClusteringConfig
from fl_defense.data.client_identity import trusted_ids_from_config
from fl_defense.attacks.config import AttackConfig, assign_attacks
from fl_defense.detection.defense_config import DefenseConfig, MULTI_HEAD


def validate_experiment_config(config):
    """Shared launcher/ServerApp checks; never rewrite requested parameters."""
    for key in ("num-clients", "num-server-rounds"):
        value = config.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer, received {value!r}")
    count = config["num-clients"]
    trusted = trusted_ids_from_config(config)
    for key in ("attacks-head-client", "clustering-head-client"):
        reference = config.get(key, "client_0")
        if reference not in trusted:
            raise ValueError(f"{key}={reference!r} is outside the trusted client group {trusted}")
    if type(config.get("trust-enabled", True)) is not bool:
        raise ValueError("trust-enabled must be a boolean")
    defense_config = DefenseConfig.from_config(config)
    if defense_config.dynamic_enabled and len(trusted) < 3:
        raise ValueError("Dynamic direction detection requires at least three trusted clients")
    if defense_config.direction_measurement_mode == MULTI_HEAD:
        if len(trusted) < 2:
            raise ValueError("multi_head_median requires at least two trusted heads (trusted-head-count >= 2)")
        if not config.get("clustering-enabled", False) or not config.get("trust-enabled", True):
            raise ValueError("multi_head_median requires clustering-enabled and trust-enabled for combined reporting")
    attacks = AttackConfig.from_config(config)
    if attacks.enabled and "model_replacement" in attacks.enabled_types:
        if attacks.replacement_start_round > config["num-server-rounds"]:
            raise ValueError("Model replacement start round exceeds configured rounds")
        if attacks.replacement_end_round > config["num-server-rounds"]:
            raise ValueError("Model replacement end round exceeds configured rounds")
    if attacks.enabled:
        assign_attacks(count, attacks, config.get('clustering-head-client', 'client_0'), trusted)
    fraction = config.get("fraction-train", 1.0)
    if type(fraction) not in (float, int) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction-train must be a finite number in [0, 1]")
    if len(trusted) > 1 and fraction != 1:
        raise ValueError("Multiple trusted heads require fraction-train=1.0 for full participation")
    enabled = config.get("clustering-enabled", False)
    if type(enabled) is not bool:
        raise ValueError("clustering-enabled must be a boolean")
    if enabled:
        defense = ClusteringConfig.from_config(config)
        defense.validate_population(count)
        # Match the application's FedAvg sampling defaults, capped for N=1.
        sampled = max(int(count * fraction), min(2, count)) if fraction > 0 else 0
        try:
            defense.validate_population(sampled)
        except ValueError as error:
            raise ValueError(
                f"This run has {count} clients but fraction-train={fraction} requests {sampled} per round. {error}"
            ) from error
