"""Serialization, integrity checks and loading of immutable baseline snapshots."""
from __future__ import annotations
import json
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union
from ..domain.constants import (
    STAGE_BASELINE_SCHEMA_VERSION,
    STAGE_BASELINE_ESTIMATOR_VERSION,
    STAGE_RESOLVER_VERSION,
    RECOVERY_FEATURE_VERSION,
    REBOUND_FORMULA_VERSION,
    STABILITY_POOL_MODALITY,
    RECOVERY_POOL_MODALITY,
    RESERVED_POOL_MODALITIES,
)
from ..domain.models import StageBaseline

logger = logging.getLogger(__name__)


def write(
    baselines: Mapping[Tuple[str, int, str], StageBaseline],
    output_path: Union[str, os.PathLike],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    if not baselines:
        raise ValueError("refusing to write an empty StageBaseline artifact")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage_records = [
        baselines[key].to_dict()
        for key in sorted(
            baselines,
            key=lambda item: (str(item[0]), int(item[1]), str(item[2])),
        )
    ]
    metadata_payload = dict(metadata or {})
    required_nonterminal = [
        baseline
        for baseline in baselines.values()
        if int(baseline.stage) >= 0
        and str(baseline.modality) not in RESERVED_POOL_MODALITIES
    ]
    stability_pools = [
        baseline
        for baseline in baselines.values()
        if int(baseline.stage) >= 0
        and str(baseline.modality) == STABILITY_POOL_MODALITY
    ]
    recovery_pools = [
        baseline
        for baseline in baselines.values()
        if int(baseline.stage) >= 0
        and str(baseline.modality) == RECOVERY_POOL_MODALITY
    ]
    observed_nonterminal_stages = sorted(
        {
            (str(baseline.family), int(baseline.stage))
            for baseline in required_nonterminal
        }
    )
    stability_pool_by_stage = {
        (str(baseline.family), int(baseline.stage)): baseline
        for baseline in stability_pools
    }
    recovery_pool_by_stage = {
        (str(baseline.family), int(baseline.stage)): baseline
        for baseline in recovery_pools
    }
    required_coverage_valid = bool(required_nonterminal) and all(
        bool(baseline.formal_valid) for baseline in required_nonterminal
    )
    component_pools_present = bool(stability_pools or recovery_pools)
    if component_pools_present:
        stability_coverage_valid = bool(observed_nonterminal_stages) and all(
            stage_key in stability_pool_by_stage
            and bool(stability_pool_by_stage[stage_key].formal_valid)
            for stage_key in observed_nonterminal_stages
        )
        recovery_coverage_valid = bool(observed_nonterminal_stages) and all(
            stage_key in recovery_pool_by_stage
            and bool(recovery_pool_by_stage[stage_key].formal_valid)
            for stage_key in observed_nonterminal_stages
        )
        # Exact modality anchors remain audit evidence. Sparse anchors do
        # not poison the artifact when both formal stage component pools
        # exist; runtime still fails closed on the current episode's W_rem.
        component_coverage_valid = bool(
            stability_coverage_valid and recovery_coverage_valid
        )
    else:
        # Backwards compatibility for explicit programmatic fixtures that
        # predate estimator v3.4 and therefore have no reserved pools.
        stability_coverage_valid = True
        recovery_coverage_valid = True
        component_coverage_valid = required_coverage_valid
    lifecycle_formal = bool(metadata_payload.get("formal_valid", True))
    metadata_payload["formal_valid"] = bool(
        lifecycle_formal and component_coverage_valid
    )
    formal_missing_reasons = list(
        metadata_payload.get("formal_missing_reasons", []) or []
    )
    if component_pools_present and not stability_coverage_valid:
        formal_missing_reasons.append(
            "formal_stability_pool_coverage_incomplete"
        )
    if component_pools_present and not recovery_coverage_valid:
        formal_missing_reasons.append(
            "formal_recovery_pool_coverage_incomplete"
        )
    metadata_payload["formal_missing_reasons"] = list(
        dict.fromkeys(str(value) for value in formal_missing_reasons)
    )
    metadata_payload["formal_required_nonterminal_coverage_valid"] = bool(
        required_coverage_valid
    )
    metadata_payload["formal_stability_pool_coverage_valid"] = bool(
        stability_coverage_valid
    )
    metadata_payload["formal_recovery_pool_coverage_valid"] = bool(
        recovery_coverage_valid
    )
    metadata_payload["required_nonterminal_anchor_count"] = len(
        required_nonterminal
    )
    metadata_payload["formal_required_nonterminal_anchor_count"] = sum(
        1 for baseline in required_nonterminal if baseline.formal_valid
    )
    metadata_payload["diagnostic_required_nonterminal_anchor_count"] = sum(
        1 for baseline in required_nonterminal if not baseline.formal_valid
    )
    metadata_payload["observed_nonterminal_stage_count"] = len(
        observed_nonterminal_stages
    )
    metadata_payload["stability_pool_count"] = len(stability_pools)
    metadata_payload["formal_stability_pool_count"] = sum(
        1 for baseline in stability_pools if baseline.formal_valid
    )
    metadata_payload["recovery_pool_count"] = len(recovery_pools)
    metadata_payload["formal_recovery_pool_count"] = sum(
        1 for baseline in recovery_pools if baseline.formal_valid
    )
    metadata_payload["formal_anchor_count"] = sum(
        1 for baseline in baselines.values() if baseline.formal_valid
    )
    metadata_payload["anchor_count"] = len(baselines)
    metadata_payload.setdefault(
        "baseline_id",
        hashlib.sha256(
            json.dumps(
                {
                    "signature": metadata_payload.get("signature", {}),
                    "source_hashes": sorted(
                        {
                            source_hash
                            for baseline in baselines.values()
                            for source_hash in baseline.source_hashes
                        }
                    ),
                    "stages": stage_records,
                    "schema_version": STAGE_BASELINE_SCHEMA_VERSION,
                    "feature_version": RECOVERY_FEATURE_VERSION,
                },
                sort_keys=True,
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    )
    payload = {
        "schema_version": STAGE_BASELINE_SCHEMA_VERSION,
        "baseline_kind": "resilience_statistical_reference",
        "baseline_scope": "stage_anchor",
        "feature_version": RECOVERY_FEATURE_VERSION,
        "formula_version": REBOUND_FORMULA_VERSION,
        "resolver_version": STAGE_RESOLVER_VERSION,
        "estimator_version": STAGE_BASELINE_ESTIMATOR_VERSION,
        "stages": stage_records,
        "metadata": metadata_payload,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload["metadata"]["artifact_integrity"] = {
        "algorithm": "sha256",
        "digest": hashlib.sha256(canonical).hexdigest(),
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return output_path


def artifact_status(
    path: Union[str, os.PathLike],
    *,
    require_formal: bool = False,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Audit schema, feature identity and serialized integrity."""

    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"baseline_unreadable:{type(exc).__name__}", {}
    if not isinstance(payload, Mapping):
        return False, "baseline_payload_not_mapping", {}
    if int(payload.get("schema_version", 0) or 0) != STAGE_BASELINE_SCHEMA_VERSION:
        return False, "stage_baseline_schema_version_mismatch", dict(payload)
    expected_versions = {
        "feature_version": RECOVERY_FEATURE_VERSION,
        "formula_version": REBOUND_FORMULA_VERSION,
        "resolver_version": STAGE_RESOLVER_VERSION,
        "estimator_version": STAGE_BASELINE_ESTIMATOR_VERSION,
    }
    for field_name, expected in expected_versions.items():
        if str(payload.get(field_name) or "") != expected:
            return False, f"{field_name}_mismatch", dict(payload)
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return False, "baseline_metadata_missing", dict(payload)
    integrity = metadata.get("artifact_integrity")
    if not isinstance(integrity, Mapping):
        return False, "baseline_integrity_missing", dict(payload)
    expected_digest = str(integrity.get("digest") or "")
    unsigned = dict(payload)
    unsigned_metadata = dict(metadata)
    unsigned_metadata.pop("artifact_integrity", None)
    unsigned["metadata"] = unsigned_metadata
    actual_digest = hashlib.sha256(
        json.dumps(
            unsigned,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if not expected_digest or expected_digest != actual_digest:
        return False, "baseline_integrity_mismatch", dict(payload)
    if not str(metadata.get("baseline_id") or ""):
        return False, "baseline_id_missing", dict(payload)
    if require_formal and not metadata.get("formal_valid", False):
        return False, "stage_baseline_formal_support_incomplete", dict(payload)
    return True, "", dict(payload)


def load(
    path: Union[str, os.PathLike],
) -> Dict[Tuple[str, int, str], StageBaseline]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    schema_version = int(payload.get("schema_version", 0) or 0)
    out: Dict[Tuple[str, int, str], StageBaseline] = {}
    for raw in payload.get("stages", []) if isinstance(payload, Mapping) else []:
        baseline = StageBaseline.from_dict(raw)
        if schema_version != STAGE_BASELINE_SCHEMA_VERSION:
            baseline.formal_valid = False
            baseline.formal_missing_reason = "legacy_stage_baseline_schema"
        out[(baseline.family, int(baseline.stage), baseline.modality)] = baseline
    return out
