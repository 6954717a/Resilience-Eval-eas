"""Versioned StageBaseline schema and measurement axes."""
from typing import Tuple

STAGE_BASELINE_SCHEMA_VERSION = 3
STAGE_BASELINE_ESTIMATOR_VERSION = (
    "stage_baseline_estimator_v3.4_hierarchical_components"
)
STAGE_RESOLVER_VERSION = "stage_resolver_v3"
# Kept as local identity constants to avoid importing the Rebound package while
# the evaluation-level StageBaseline package is initialized. Executable shared
# helpers are imported lazily at their call sites.
RECOVERY_FEATURE_VERSION = "recovery_features_v3"
REBOUND_FORMULA_VERSION = "rebound_c_rec_v3"
DEFAULT_FORMAL_MIN_TRAJECTORIES = 3
DEFAULT_FORMAL_MIN_TRANSITIONS = 30

# Reserved, non-runtime action modalities.  They keep the family x stage
# component pools in the same immutable artifact as the exact
# family x stage x modality anchors without pretending that either pool was an
# observed action modality.
STABILITY_POOL_MODALITY = "__stability__"
RECOVERY_POOL_MODALITY = "__recovery__"
RESERVED_POOL_MODALITIES = frozenset(
    {STABILITY_POOL_MODALITY, RECOVERY_POOL_MODALITY}
)


# Modalities tracked for the cognitive / physical work decomposition
_COGNITIVE_MODALITIES = ("pln", "per", "coord")
_PHYSICAL_MODALITIES = ("nav", "man", "redo")
ALL_WORK_MODALITIES = _COGNITIVE_MODALITIES + _PHYSICAL_MODALITIES


# ----------------------------------------------------------------------
# Per-dimension sub-baseline
# ----------------------------------------------------------------------
BASELINE_DIMENSIONS: Tuple[str, ...] = ("plan", "sim", "runtime")
