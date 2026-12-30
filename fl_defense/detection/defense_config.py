"""Effective settings for the four-component defense (flat Flower config)."""

from dataclasses import asdict, dataclass, fields
import math


ROUND_START_GLOBAL = "round_start_global_model"
ALL_CLIENT_MEAN = "unweighted_all_client_mean"
DIRECTION_REFERENCES = (ROUND_START_GLOBAL, ALL_CLIENT_MEAN)
SINGLE_HEAD = "single_head"
MULTI_HEAD = "multi_head_median"
LEGACY = "legacy"
SHADOW = "shadow"
ENFORCE = "enforce"
DETECTION_MODES = (LEGACY, SHADOW, ENFORCE)
BASELINE = "trusted_mad"
PAIRWISE = "trusted_pairwise_mad"
WITHIN = "trusted_within_mad"
COMBINED = "trusted_combined_mad"
CUTOFF_METHODS = (BASELINE, PAIRWISE, WITHIN, COMBINED)


def finite_range(name, value, lower, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite and in [{lower}, {upper}]")


@dataclass(frozen=True)
class DefenseConfig:
    direction_threshold_degrees: float = 90.0
    direction_epsilon: float = 1e-12
    direction_reference: str = ROUND_START_GLOBAL
    magnitude_threshold: float = 0.25
    magnitude_boundary_rtol: float = 1e-5
    magnitude_boundary_atol: float = 1e-8
    magnitude_reference: str = "round_start_global_model"
    validation_accuracy_tolerance: float = 0.06
    trust_threshold: float = 0.50
    trust_weight_clustering: float = 0.25
    trust_weight_direction: float = 0.25
    trust_weight_magnitude: float = 0.25
    trust_weight_validation: float = 0.25
    direction_measurement_mode: str = SINGLE_HEAD
    direction_detection_mode: str = LEGACY
    direction_cutoff_method: str = BASELINE
    direction_mad_multiplier: float = 3.0
    direction_min_spread_degrees: float = 0.5
    direction_save_cutoff_analysis: bool = True
    direction_pairwise_mad_multiplier: float = 4.2
    direction_within_mad_multiplier: float = 4.2
    direction_combined_mad_multiplier: float = 4.2

    def __post_init__(self):
        finite_range("direction_threshold_degrees", self.direction_threshold_degrees, 0, 180)
        finite_range("direction_epsilon", self.direction_epsilon, 0, math.inf)
        if self.direction_epsilon == 0:
            raise ValueError("direction_epsilon must be positive")
        for name in ("magnitude_threshold", "validation_accuracy_tolerance", "trust_threshold"):
            finite_range(name, getattr(self, name), 0, 1)
        for name in ("magnitude_boundary_rtol", "magnitude_boundary_atol"):
            finite_range(name, getattr(self, name), 0, math.inf)
        if self.direction_reference not in DIRECTION_REFERENCES:
            raise ValueError(f"Unsupported direction reference {self.direction_reference!r}; "
                             f"expected one of {DIRECTION_REFERENCES}")
        if self.direction_measurement_mode not in (SINGLE_HEAD, MULTI_HEAD):
            raise ValueError("direction-measurement-mode must be single_head or multi_head_median")
        if self.direction_detection_mode not in DETECTION_MODES:
            raise ValueError("direction-detection-mode must be legacy, shadow or enforce")
        if self.direction_cutoff_method not in CUTOFF_METHODS:
            raise ValueError(f"direction-cutoff-method must be one of {CUTOFF_METHODS}")
        for method, value in self.multipliers.items():
            name = method.replace("trusted_", "direction-").replace("_", "-") + "-multiplier"
            finite_range(name, value, 0, math.inf)
            if value == 0:
                raise ValueError(f"{name} must be positive")
        finite_range("direction-min-spread-degrees", self.direction_min_spread_degrees, 0, 180)
        if type(self.direction_save_cutoff_analysis) is not bool:
            raise ValueError("direction-save-cutoff-analysis must be Boolean")
        if self.dynamic_enabled and self.direction_measurement_mode != MULTI_HEAD:
            raise ValueError("shadow and enforce require direction-measurement-mode=multi_head_median")
        if self.direction_measurement_mode == MULTI_HEAD and self.direction_reference != ROUND_START_GLOBAL:
            raise ValueError("multi_head_median requires direction-reference=round_start_global_model")
        if self.magnitude_reference != "round_start_global_model":
            raise ValueError("Magnitude requires the round_start_global_model reference")
        validate_trust_weights(self.weights)

    @property
    def multipliers(self):
        return {BASELINE: self.direction_mad_multiplier, PAIRWISE: self.direction_pairwise_mad_multiplier,
                WITHIN: self.direction_within_mad_multiplier, COMBINED: self.direction_combined_mad_multiplier}

    @property
    def dynamic_enabled(self):
        return self.direction_detection_mode != LEGACY

    @property
    def weights(self):
        return {name: getattr(self, "trust_weight_" + name)
                for name in ("clustering", "direction", "magnitude", "validation")}

    @classmethod
    def from_config(cls, config):
        return cls(**{f.name: config[f.name.replace("_", "-")]
                      for f in fields(cls) if f.name.replace("_", "-") in config})

    def effective(self):
        return asdict(self)


def validate_trust_weights(weights):
    if set(weights) != {"clustering", "direction", "magnitude", "validation"}:
        raise ValueError("Trust requires exactly four component weights")
    for name, value in weights.items():
        finite_range(name, value, 0, 1)
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Trust weights must sum to 1")
