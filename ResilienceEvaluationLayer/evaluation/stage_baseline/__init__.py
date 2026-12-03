"""Public StageBaseline API: domain models, estimation, storage, and runtime access."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .domain.anchors import StageAnchor, StageResolver
from .domain.alignment import (
    STAGE_BASELINE_ALIGNMENT_SCOPE,
    baseline_episode_matches,
    baseline_supported_episode_ids,
    judge_models_match,
    normalize_judge_model,
    stage_baseline_alignment_key,
)
from .domain.constants import (
    ALL_WORK_MODALITIES,
    BASELINE_DIMENSIONS,
    DEFAULT_FORMAL_MIN_TRAJECTORIES,
    DEFAULT_FORMAL_MIN_TRANSITIONS,
    REBOUND_FORMULA_VERSION,
    RECOVERY_FEATURE_VERSION,
    RECOVERY_POOL_MODALITY,
    RESERVED_POOL_MODALITIES,
    STABILITY_POOL_MODALITY,
    STAGE_BASELINE_ESTIMATOR_VERSION,
    STAGE_BASELINE_SCHEMA_VERSION,
    STAGE_RESOLVER_VERSION,
)
from .domain.models import StageBaseline, StageBaselineDim

_LAZY_EXPORTS = {
    "StageBaselineEstimator": ".estimation.estimator",
    "StageBaselineEvidence": ".storage.evidence_store",
    "StageBaselineEvidenceStore": ".storage.evidence_store",
    "STAGE_BASELINE_EVIDENCE_SCHEMA_VERSION": ".storage.evidence_store",
    "StageBaselineProvider": ".provider",
    "main": ".cli",
}

if TYPE_CHECKING:
    from .cli import main
    from .estimation.estimator import StageBaselineEstimator
    from .provider import StageBaselineProvider
    from .storage.evidence_store import (
        STAGE_BASELINE_EVIDENCE_SCHEMA_VERSION,
        StageBaselineEvidence,
        StageBaselineEvidenceStore,
    )


def __getattr__(name: str) -> Any:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "StageAnchor", "StageResolver", "StageBaseline", "StageBaselineDim",
    "StageBaselineEstimator", "StageBaselineProvider", "StageBaselineEvidence",
    "StageBaselineEvidenceStore", "STAGE_BASELINE_EVIDENCE_SCHEMA_VERSION",
    "STAGE_BASELINE_ALIGNMENT_SCOPE", "baseline_episode_matches",
    "baseline_supported_episode_ids", "judge_models_match", "normalize_judge_model",
    "stage_baseline_alignment_key", "ALL_WORK_MODALITIES", "BASELINE_DIMENSIONS",
    "DEFAULT_FORMAL_MIN_TRAJECTORIES", "DEFAULT_FORMAL_MIN_TRANSITIONS",
    "REBOUND_FORMULA_VERSION", "RECOVERY_FEATURE_VERSION", "RECOVERY_POOL_MODALITY",
    "RESERVED_POOL_MODALITIES", "STABILITY_POOL_MODALITY",
    "STAGE_BASELINE_ESTIMATOR_VERSION", "STAGE_BASELINE_SCHEMA_VERSION",
    "STAGE_RESOLVER_VERSION", "main",
]
