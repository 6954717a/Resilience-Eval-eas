"""Persistent baseline selection, evidence storage and per-episode composition."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import hashlib
import json

from habitat_llm.evaluation.perturbation import PerturbationSpec
from habitat_llm.evaluation.stage_baseline import (
    STAGE_BASELINE_ALIGNMENT_SCOPE,
    StageBaselineEstimator,
    StageBaselineEvidenceStore,
    judge_models_match,
    baseline_supported_episode_ids,
)

from habitat_llm.evaluation.exports.io import (write_json)
from habitat_llm.evaluation.experiments.calibration.baseline_identity import (
    _identity_digest,
    _slugify,
    build_stage_baseline_signature,
)
from habitat_llm.evaluation.experiments.configuration import (resolve_persistent_baseline_dir)


def resolve_judge_baseline_root(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> Path:
    """Return the persistent root dedicated to one reward Judge model."""
    judge_slug = _slugify(
        signature.get("judge_model_slug") or signature.get("judge_model"),
        default="unconfigured-judge",
    )
    return resolve_persistent_baseline_dir(stage_baseline_cfg) / judge_slug


def resolve_runtime_baseline_root(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> Path:
    subdir = str(stage_baseline_cfg.get("runtime_subdir", "runtime")).strip()
    return resolve_judge_baseline_root(stage_baseline_cfg, signature) / (
        subdir or "runtime"
    )


def resolve_statistics_baseline_root(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> Path:
    subdir = str(stage_baseline_cfg.get("statistics_subdir", "statistics")).strip()
    return resolve_judge_baseline_root(stage_baseline_cfg, signature) / (
        subdir or "statistics"
    )


def resolve_stage_baseline_evidence_store(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> StageBaselineEvidenceStore:
    strict = signature.get("alignment_scope") == "frozen_critic"
    contract_id = str(signature["baseline_contract_id"]) if strict else "judge_episode_baseline"
    contract_metadata = {
        "judge_model": signature.get("judge_model"),
        "alignment_scope": STAGE_BASELINE_ALIGNMENT_SCOPE,
    }
    if strict:
        contract_metadata.update({
            "alignment_scope": "frozen_critic",
            "state_encoder_id": signature.get("state_encoder_id"),
            "value_checkpoint_id": signature.get("value_checkpoint_id"),
            "reward_shaper_signature": signature.get("reward_shaper_signature"),
            "dataset_content_hash": signature.get("dataset_content_hash"),
        })
    return StageBaselineEvidenceStore(
        resolve_judge_baseline_root(stage_baseline_cfg, signature),
        contract_id=contract_id,
        contract_metadata=contract_metadata,
    )


def plan_stage_baseline_calibration(
    *,
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
    episode_ids: Sequence[Any],
) -> Dict[str, Any]:
    """Schedule the missing cells of the configured fixed clean-seed grid."""

    store = resolve_stage_baseline_evidence_store(stage_baseline_cfg, signature)
    store.ensure_contract()
    episodes = [str(value) for value in episode_ids]
    observed = store.evidence_seed_map(episodes)
    seed_cfg = dict(stage_baseline_cfg.get("seed_lifecycle", {}) or {})
    initial = [
        int(value)
        for value in seed_cfg.get(
            "initial_calibration_seeds",
            seed_cfg.get("calibration_seeds", [0, 1, 2]),
        )
    ]
    evaluation = sorted(
        {int(value) for value in seed_cfg.get("evaluation_seeds", [0, 1, 2])}
    )
    latest = store.latest_snapshot()
    latest_baseline_id = ""
    if latest is not None:
        try:
            with open(latest, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            metadata = payload.get("metadata", {})
            latest_baseline_id = str(metadata.get("baseline_id") or "")
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
            pass

    scheduled: Dict[int, List[str]] = defaultdict(list)
    for episode_id in episodes:
        present = set(observed.get(episode_id, []))
        for seed in initial:
            if seed not in present:
                scheduled[int(seed)].append(episode_id)

    return {
        "contract_id": store.contract_id,
        "contract_root": str(store.contract_root),
        "observed_seed_map": observed,
        "initial_calibration_seeds": initial,
        "evaluation_seeds": evaluation,
        "scheduled": [
            {"seed": seed, "episode_ids": values}
            for seed, values in sorted(scheduled.items())
        ],
        "latest_snapshot": str(latest) if latest else None,
        "latest_baseline_id": latest_baseline_id,
        "latest_available": latest is not None,
        "trajectory_count_by_episode": {
            episode_id: len(set(observed.get(episode_id, [])))
            for episode_id in episodes
        },
        "materialize_existing_evidence": bool(
            not scheduled and latest is None and any(observed.values())
        ),
        "reuse_policy": str(
            stage_baseline_cfg.get("reuse_policy", "reuse_and_extend")
        ),
    }


def _episode_aggregate_cfg(
    stage_baseline_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    raw = stage_baseline_cfg.get("episode_aggregate", {}) if stage_baseline_cfg else {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def resolve_episode_aggregate_root(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> Path:
    cfg = _episode_aggregate_cfg(stage_baseline_cfg)
    subdir = str(cfg.get("subdir", "by_episode")).strip() or "by_episode"
    return resolve_statistics_baseline_root(stage_baseline_cfg, signature) / subdir


def _signature_dataset_slug(signature: Mapping[str, Any]) -> str:
    dataset_path = str(signature.get("dataset_path") or "dataset")
    dataset_name = _slugify(Path(dataset_path).stem or "dataset", default="dataset")
    normalized_path = dataset_path.replace("\\", "/")
    return f"{dataset_name}__{_identity_digest(normalized_path, length=10)}"


def _episode_baseline_identity_slug(signature: Mapping[str, Any]) -> str:
    identity = str(
        signature.get("episode_baseline_signature")
        or signature.get("signature")
        or ""
    ).strip()
    if not identity:
        raise ValueError("StageBaseline signature has no episode merge identity")
    return f"identity-{_slugify(identity, default='missing-identity')}"


def _episode_set_slug(episode_ids: Sequence[Any]) -> str:
    ids = [str(ep) for ep in episode_ids]
    if not ids:
        return "eps-all"
    head = "_".join(_slugify(ep, default="ep") for ep in ids[:6])
    digest = hashlib.sha1(
        json.dumps(ids, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:10]
    suffix = "-etc" if len(ids) > 6 else ""
    return f"eps-{head}{suffix}__{digest}"


def _episode_baseline_path(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
    episode_id: Any,
) -> Path:
    root = resolve_episode_aggregate_root(stage_baseline_cfg, signature)
    dataset_slug = _signature_dataset_slug(signature)
    identity_slug = _episode_baseline_identity_slug(signature)
    ep_slug = _slugify(episode_id, default="unknown")
    return (
        root
        / dataset_slug
        / identity_slug
        / f"episode_{ep_slug}"
        / "stage_baseline.json"
    )


def _runtime_episode_baseline_path(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
    episode_id: Any,
    runtime_record_id: Optional[str],
) -> Path:
    dataset_slug = _signature_dataset_slug(signature)
    identity_slug = _episode_baseline_identity_slug(signature)
    ep_slug = _slugify(episode_id, default="unknown")
    record_slug = _slugify(
        runtime_record_id or signature.get("signature"),
        default="clean",
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = f"stage_baseline__{record_slug}__{timestamp}.json"
    return (
        resolve_runtime_baseline_root(stage_baseline_cfg, signature)
        / dataset_slug
        / identity_slug
        / f"episode_{ep_slug}"
        / filename
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stage_baseline_signature_status(
    path: Path,
    expected_signature: Mapping[str, Any],
    *,
    episode_scope: bool = False,
) -> Tuple[bool, str]:
    """Check that a readable baseline belongs to the configured Judge."""

    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"baseline_unreadable:{type(exc).__name__}"
    if not isinstance(payload, Mapping):
        return False, "baseline_payload_not_mapping"
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return False, "baseline_metadata_missing"
    recorded_signature = metadata.get("signature", {})
    if not isinstance(recorded_signature, Mapping):
        recorded_signature = {}
    expected_judge = str(expected_signature.get("judge_model") or "").strip()
    recorded_judge = str(
        metadata.get("judge_model")
        or recorded_signature.get("judge_model")
        or ""
    ).strip()
    if expected_judge and not judge_models_match(expected_judge, recorded_judge):
        return False, "judge_model_mismatch"
    if expected_signature.get("alignment_scope") == "frozen_critic":
        valid, reason, _ = StageBaselineEstimator.artifact_status(path, require_formal=True)
        if not valid:
            return False, reason
        if recorded_signature.get("baseline_contract_id") != expected_signature.get("baseline_contract_id"):
            return False, "frozen_baseline_contract_mismatch"
        expected_episodes = {str(value) for value in expected_signature.get("episode_ids", [])}
        supported = set(baseline_supported_episode_ids(metadata))
        if expected_episodes - supported:
            return False, "stage_baseline_episode_coverage_incomplete"
    stages = payload.get("stages")
    if not isinstance(stages, list) or not stages:
        return False, "stage_baseline_statistics_missing"
    return True, ""


def _load_validated_stage_baselines(
    path: Path,
    expected_signature: Mapping[str, Any],
    *,
    episode_scope: bool = False,
) -> Dict[Tuple[str, int, str], Any]:
    valid, reason = _stage_baseline_signature_status(
        path,
        expected_signature,
        episode_scope=episode_scope,
    )
    if not valid:
        raise ValueError(
            f"Refusing to load StageBaseline with incompatible identity at "
            f"{path}: {reason}"
        )
    return StageBaselineEstimator.load(path)


def _baseline_total_samples(baselines: Mapping[Tuple[str, int, str], Any]) -> int:
    total = 0
    for baseline in baselines.values():
        try:
            total += int(getattr(baseline, "n_samples", 0) or 0)
        except (TypeError, ValueError):
            continue
    return int(total)


def _anchor_key_to_record(
    key: Tuple[str, int, str],
    baseline: Optional[Any] = None,
) -> Dict[str, Any]:
    family, stage, modality = key
    record: Dict[str, Any] = {
        "family": str(family),
        "stage": int(stage),
        "modality": str(modality),
    }
    if baseline is not None:
        try:
            record["n_samples"] = int(getattr(baseline, "n_samples", 0) or 0)
        except (TypeError, ValueError):
            record["n_samples"] = 0
        for attr in ("W_rem_star_swe", "W_rem_seg_bar", "tau_star"):
            try:
                record[attr] = float(getattr(baseline, attr))
            except (TypeError, ValueError, AttributeError):
                continue
        for attr in ("n_transitions", "n_trajectories", "n_seeds"):
            try:
                record[attr] = int(getattr(baseline, attr))
            except (TypeError, ValueError, AttributeError):
                record[attr] = 0
        record["formal_valid"] = bool(getattr(baseline, "formal_valid", False))
        record["formal_missing_reason"] = str(
            getattr(baseline, "formal_missing_reason", "") or ""
        )
        record["recovery_covariance_rank"] = dict(
            getattr(baseline, "recovery_covariance_rank", {}) or {}
        )
        record["recovery_covariance_condition"] = dict(
            getattr(baseline, "recovery_covariance_condition", {}) or {}
        )
        record["recovery_covariance_condition_reason"] = dict(
            getattr(baseline, "recovery_covariance_condition_reason", {}) or {}
        )
        record["recovery_covariance_shrinkage"] = dict(
            getattr(baseline, "recovery_covariance_shrinkage", {}) or {}
        )
        record["recovery_covariance_scope"] = dict(
            getattr(baseline, "recovery_covariance_scope", {}) or {}
        )
        record["recovery_covariance_source"] = dict(
            getattr(baseline, "recovery_covariance_source", {}) or {}
        )
        record["formal_support_scope"] = str(
            getattr(baseline, "formal_support_scope", "exact_stage")
            or "exact_stage"
        )
        episode_stage_work = dict(
            getattr(baseline, "W_rem_star_by_episode_stage", {}) or {}
        )
        record["remaining_work_episode_count"] = len(episode_stage_work)
        record["remaining_work_episode_ids"] = sorted(
            str(value) for value in episode_stage_work
        )
        record["duplicate_episode_seed_trajectories"] = list(
            getattr(baseline, "duplicate_episode_seed_trajectories", []) or []
        )
    return record


def _anchor_records(
    baselines: Mapping[Tuple[str, int, str], Any],
    keys: Optional[Sequence[Tuple[str, int, str]]] = None,
) -> List[Dict[str, Any]]:
    selected = list(keys) if keys is not None else list(baselines.keys())
    return [
        _anchor_key_to_record(key, baselines.get(key))
        for key in sorted(selected, key=lambda item: (str(item[0]), int(item[1]), str(item[2])))
    ]


def _baseline_provenance(
    baselines: Mapping[Tuple[str, int, str], Any],
) -> Dict[str, Any]:
    trajectory_ids = sorted(
        {
            str(value)
            for baseline in baselines.values()
            for value in getattr(baseline, "trajectory_ids", [])
        }
    )
    seed_ids = sorted(
        {
            int(value)
            for baseline in baselines.values()
            for value in getattr(baseline, "seed_ids", [])
        }
    )
    source_hashes = sorted(
        {
            str(value)
            for baseline in baselines.values()
            for value in getattr(baseline, "source_hashes", [])
        }
    )
    return {
        "trajectory_ids": trajectory_ids,
        "seed_ids": seed_ids,
        "source_hashes": source_hashes,
        "formal_anchor_count": sum(
            1 for baseline in baselines.values() if bool(getattr(baseline, "formal_valid", False))
        ),
        "diagnostic_anchor_count": sum(
            1 for baseline in baselines.values() if not bool(getattr(baseline, "formal_valid", False))
        ),
    }


def _calibration_completeness(
    *,
    signature: Mapping[str, Any],
    baselines: Mapping[Tuple[str, int, str], Any],
    estimator_stats: Mapping[str, Any],
) -> Dict[str, Any]:
    expected_episode_ids = [str(value) for value in signature.get("episode_ids", [])]
    expected_seeds = [int(value) for value in signature.get("calibration_seeds", signature.get("seeds", []))]
    succeeded = [dict(value) for value in estimator_stats.get("succeeded_trajectories", [])]
    succeeded_pairs = [
        (str(value.get("episode_id")), int(value["seed"]))
        for value in succeeded
        if value.get("episode_id") is not None and value.get("seed") is not None
    ]
    succeeded_counts = Counter(succeeded_pairs)
    succeeded_keys = set(succeeded_counts)
    expected_keys = {
        (episode_id, seed)
        for episode_id in expected_episode_ids
        for seed in expected_seeds
    }
    missing = sorted(expected_keys - succeeded_keys)
    unexpected = sorted(succeeded_keys - expected_keys)
    duplicates = sorted(
        (episode_id, seed, count)
        for (episode_id, seed), count in succeeded_counts.items()
        if count > 1
    )
    missing_seed_metadata = [
        dict(value) for value in succeeded if value.get("seed") is None
    ]
    provenance = _baseline_provenance(baselines)
    reasons: List[str] = []
    if not expected_episode_ids:
        reasons.append("expected_episode_ids_missing")
    if not expected_seeds:
        reasons.append("calibration_seeds_missing")
    if missing:
        reasons.append("calibration_trajectories_incomplete")
    if unexpected:
        reasons.append("unexpected_calibration_trajectories")
    if duplicates:
        reasons.append("duplicate_episode_seed_trajectories")
    if missing_seed_metadata:
        reasons.append("calibration_seed_metadata_missing")
    if provenance["formal_anchor_count"] <= 0:
        reasons.append("no_formal_anchor")
    return {
        "formal_valid": not reasons,
        "formal_missing_reasons": reasons,
        "expected_episode_ids": expected_episode_ids,
        "expected_seeds": expected_seeds,
        "expected_trajectories": [
            {"episode_id": episode_id, "seed": seed}
            for episode_id, seed in sorted(expected_keys)
        ],
        "succeeded_trajectories": succeeded,
        "missing_trajectories": [
            {"episode_id": episode_id, "seed": seed}
            for episode_id, seed in missing
        ],
        "unexpected_trajectories": [
            {"episode_id": episode_id, "seed": seed}
            for episode_id, seed in unexpected
        ],
        "duplicate_trajectories": [
            {"episode_id": episode_id, "seed": seed, "count": count}
            for episode_id, seed, count in duplicates
        ],
        "missing_seed_metadata_trajectories": missing_seed_metadata,
        "excluded_trajectories": list(
            estimator_stats.get("excluded_trajectories", [])
        ),
        "source_hashes": list(estimator_stats.get("source_hashes", [])),
        **provenance,
    }


def _anchor_update_summary(
    existing: Mapping[Tuple[str, int, str], Any],
    incoming: Mapping[Tuple[str, int, str], Any],
    merged: Mapping[Tuple[str, int, str], Any],
) -> Dict[str, Any]:
    existing_keys = set(existing.keys())
    incoming_keys = set(incoming.keys())
    merged_keys = set(merged.keys())
    new_keys = incoming_keys - existing_keys
    updated_keys = incoming_keys & existing_keys
    retained_keys = existing_keys - incoming_keys
    return {
        "existing_anchor_count": len(existing_keys),
        "incoming_anchor_count": len(incoming_keys),
        "merged_anchor_count": len(merged_keys),
        "new_anchor_count": len(new_keys),
        "updated_anchor_count": len(updated_keys),
        "retained_anchor_count": len(retained_keys),
        "incoming_anchors": _anchor_records(incoming),
        "new_anchors": _anchor_records(merged, list(new_keys)),
        "updated_anchors": _anchor_records(merged, list(updated_keys)),
        "retained_anchors": _anchor_records(merged, list(retained_keys)),
        "merged_anchors": _anchor_records(merged),
    }


def resolve_persistent_hash_baseline_path(
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
) -> Path:
    archive_subdir = str(
        stage_baseline_cfg.get("archive_subdir", "archives")
    ).strip()
    return (
        resolve_statistics_baseline_root(stage_baseline_cfg, signature)
        / (archive_subdir or "archives")
        / str(signature["archive_filename"])
    )


def compose_episode_aggregate_baseline(
    *,
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
    episode_ids: Sequence[Any],
) -> Optional[Path]:
    """Compose per-episode persistent baselines into one loadable file."""
    cfg = _episode_aggregate_cfg(stage_baseline_cfg)
    if not bool(cfg.get("enabled", True)):
        return None
    ids = [str(ep) for ep in episode_ids if str(ep)]
    if not ids:
        return None

    allow_partial = bool(cfg.get("allow_partial_compose", False))
    combined: Dict[Tuple[str, int, str], Any] = {}
    used_paths: List[str] = []
    used_episode_records: List[Dict[str, Any]] = []
    missing_ids: List[str] = []
    incomplete_episode_ids: List[str] = []
    unexpected_seed_episode_ids: List[str] = []
    expected_seeds = {
        int(value)
        for value in signature.get("calibration_seeds", signature.get("seeds", []))
    }
    for ep_id in ids:
        ep_path = _episode_baseline_path(stage_baseline_cfg, signature, ep_id)
        if not ep_path.exists():
            missing_ids.append(ep_id)
            continue
        ep_baselines = _load_validated_stage_baselines(
            ep_path,
            signature,
            episode_scope=True,
        )
        if not ep_baselines:
            missing_ids.append(ep_id)
            continue
        combined = StageBaselineEstimator.merge_baseline_maps(combined, ep_baselines)
        episode_provenance = _baseline_provenance(ep_baselines)
        observed_seeds = set(episode_provenance["seed_ids"])
        missing_seeds = sorted(expected_seeds - observed_seeds)
        unexpected_seeds = sorted(observed_seeds - expected_seeds)
        if missing_seeds:
            incomplete_episode_ids.append(ep_id)
        if unexpected_seeds:
            unexpected_seed_episode_ids.append(ep_id)
        used_paths.append(str(ep_path))
        used_episode_records.append(
            {
                "episode_id": str(ep_id),
                "path": str(ep_path),
                "baseline_entry_count": len(ep_baselines),
                "total_samples": _baseline_total_samples(ep_baselines),
                "seed_ids": episode_provenance["seed_ids"],
                "source_hashes": episode_provenance["source_hashes"],
                "missing_seed_ids": missing_seeds,
                "unexpected_seed_ids": unexpected_seeds,
            }
        )

    if not combined:
        return None

    root = resolve_statistics_baseline_root(stage_baseline_cfg, signature)
    dataset_slug = _signature_dataset_slug(signature)
    identity_slug = _episode_baseline_identity_slug(signature)
    output_path = (
        root
        / "composed"
        / dataset_slug
        / identity_slug
        / f"stage_baseline__{_episode_set_slug(ids)}__episode_aggregate.json"
    )
    composed_provenance = _baseline_provenance(combined)
    formal_reasons: List[str] = []
    if missing_ids:
        formal_reasons.append("missing_episode_baselines")
    if incomplete_episode_ids:
        formal_reasons.append("incomplete_calibration_seed_coverage")
    if unexpected_seed_episode_ids:
        formal_reasons.append("unexpected_calibration_seed_coverage")
    if composed_provenance["formal_anchor_count"] <= 0:
        formal_reasons.append("no_formal_anchor")
    metadata = {
        "baseline_kind": "episode_aggregate_composed",
        "signature": dict(signature),
        "judge_model": str(signature.get("judge_model") or ""),
        "judge_model_source": str(signature.get("judge_model_source") or ""),
        "judge_base_url": str(signature.get("judge_base_url") or ""),
        "dataset_path": str(signature.get("dataset_path") or ""),
        "episode_ids": ids,
        "used_episode_baseline_paths": used_paths,
        "used_episode_baselines": used_episode_records,
        "used_episode_baseline_count": len(used_episode_records),
        "missing_episode_ids": missing_ids,
        "incomplete_episode_ids": sorted(incomplete_episode_ids),
        "unexpected_seed_episode_ids": sorted(unexpected_seed_episode_ids),
        "expected_calibration_seeds": sorted(expected_seeds),
        "allow_partial_compose": allow_partial,
        "formal_valid": not formal_reasons,
        "formal_missing_reasons": formal_reasons,
        **composed_provenance,
        "baseline_entry_count": len(combined),
        "total_samples": _baseline_total_samples(combined),
        "composed_anchors": _anchor_records(combined),
        "merge_method": "sample_weighted_summary_merge",
        "created_at": _utc_now_iso(),
    }
    StageBaselineEstimator.write(combined, output_path, metadata=metadata)
    write_json(output_path.with_suffix(".manifest.json"), metadata)
    return output_path


def resolve_stage_baseline_startup_candidate(
    *,
    config: Optional[Mapping[str, Any]],
    resilience_cfg: Mapping[str, Any],
    clean_specs: Sequence[PerturbationSpec],
    run_local_path: Path,
    baseline_override_path: Optional[Path] = None,
) -> Dict[str, Any]:
    stage_baseline_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    signature = build_stage_baseline_signature(
        config=config,
        resilience_cfg=resilience_cfg,
        clean_specs=clean_specs,
    )
    persistent_hash_path = resolve_persistent_hash_baseline_path(
        stage_baseline_cfg,
        signature,
    )
    result: Dict[str, Any] = {
        "signature": dict(signature),
        "run_local_hash_path": str(run_local_path),
        "run_local_hash_exists": bool(run_local_path.exists()),
        "run_local_hash_valid": False,
        "run_local_hash_invalid_reason": "",
        "persistent_hash_path": str(persistent_hash_path),
        "persistent_hash_exists": bool(persistent_hash_path.exists()),
        "persistent_hash_valid": False,
        "persistent_hash_invalid_reason": "",
        "episode_aggregate_enabled": bool(
            _episode_aggregate_cfg(stage_baseline_cfg).get("enabled", True)
        ),
        "source": "missing",
        "selected_path": None,
        "fallback_reason": "",
    }

    if baseline_override_path is not None:
        override_path = Path(baseline_override_path)
        if not override_path.exists():
            raise ValueError(
                f"Explicit StageBaseline override does not exist: {override_path}"
            )
        valid, reason = _stage_baseline_signature_status(
            override_path,
            signature,
            episode_scope=True,
        )
        if not valid:
            raise ValueError(
                "Refusing explicit StageBaseline override with a different "
                f"Judge or no statistics at {override_path}: {reason}"
            )
        result.update(
            {
                "source": "explicit_override",
                "selected_path": str(override_path),
                "selected_path_exists": True,
                "explicit_override_valid": True,
                "explicit_override_invalid_reason": "",
            }
        )
        return result

    evidence_store: Optional[StageBaselineEvidenceStore] = None
    if bool(stage_baseline_cfg.get("evidence_store_enabled", True)):
        evidence_store = resolve_stage_baseline_evidence_store(
            stage_baseline_cfg, signature
        )
        latest_snapshot = evidence_store.latest_snapshot()
        result["contract_snapshot_path"] = (
            str(latest_snapshot) if latest_snapshot is not None else None
        )
        if latest_snapshot is not None:
            valid, reason = _stage_baseline_signature_status(
                latest_snapshot,
                signature,
            )
            result["contract_snapshot_valid"] = bool(valid)
            result["contract_snapshot_invalid_reason"] = str(reason or "")
            if valid:
                result.update(
                    {
                        "source": "contract_snapshot",
                        "selected_path": str(latest_snapshot),
                        "selected_path_exists": True,
                    }
                )
                return result

    if run_local_path.exists():
        valid, reason = _stage_baseline_signature_status(
            run_local_path,
            signature,
        )
        result["run_local_hash_valid"] = valid
        result["run_local_hash_invalid_reason"] = reason
        if valid:
            result.update(
                {
                    "source": "run_local_hash",
                    "selected_path": str(run_local_path),
                    "selected_path_exists": True,
                }
            )
            return result

    if persistent_hash_path.exists():
        valid, reason = _stage_baseline_signature_status(
            persistent_hash_path,
            signature,
        )
        result["persistent_hash_valid"] = valid
        result["persistent_hash_invalid_reason"] = reason
        if valid:
            result.update(
                {
                    "source": "persistent_hash",
                    "selected_path": str(persistent_hash_path),
                    "selected_path_exists": True,
                }
            )
            return result

    cfg = _episode_aggregate_cfg(stage_baseline_cfg)
    if not bool(cfg.get("enabled", True)) or not bool(
        cfg.get("fallback_when_hash_missing", True)
    ):
        result["fallback_reason"] = "hash_baseline_missing_episode_aggregate_disabled"
        result["selected_path_exists"] = False
        return result

    composed_path = compose_episode_aggregate_baseline(
        stage_baseline_cfg=stage_baseline_cfg,
        signature=signature,
        episode_ids=signature.get("episode_ids") or (),
    )
    result["episode_aggregate_composed_path"] = (
        str(composed_path) if composed_path else None
    )
    result["episode_aggregate_composed_exists"] = bool(
        composed_path is not None and composed_path.exists()
    )
    if composed_path is not None and composed_path.exists():
        composed_valid, composed_reason = _stage_baseline_signature_status(
            composed_path,
            signature,
            episode_scope=True,
        )
        result["episode_aggregate_composed_valid"] = composed_valid
        result["episode_aggregate_composed_invalid_reason"] = composed_reason
        if composed_valid:
            result.update(
                {
                    "source": "episode_aggregate_composed",
                    "selected_path": str(composed_path),
                    "selected_path_exists": True,
                    "fallback_reason": "hash_baseline_missing",
                }
            )
        else:
            result.update(
                {
                    "selected_path_exists": False,
                    "fallback_reason": (
                        "episode_aggregate_unavailable:" + composed_reason
                    ),
                }
            )
    else:
        invalid_candidates = [
            reason
            for reason in (
                result.get("run_local_hash_invalid_reason"),
                result.get("persistent_hash_invalid_reason"),
            )
            if reason
        ]
        result.update(
            {
                "selected_path_exists": False,
                "fallback_reason": (
                    "hash_baseline_identity_invalid:"
                    + "|".join(str(reason) for reason in invalid_candidates)
                    if invalid_candidates
                    else "hash_baseline_missing_episode_aggregate_unavailable"
                ),
            }
        )
    return result


def update_episode_aggregated_baselines(
    *,
    estimator: StageBaselineEstimator,
    episode_baselines: Mapping[str, Mapping[Tuple[str, int, str], Any]],
    episode_stats: Mapping[str, Any],
    stage_baseline_cfg: Mapping[str, Any],
    signature: Mapping[str, Any],
    runtime_record_id: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = _episode_aggregate_cfg(stage_baseline_cfg)
    if not bool(cfg.get("enabled", True)):
        return {}

    merge_existing = bool(cfg.get("merge_existing", True))
    written_paths: Dict[str, str] = {}
    runtime_paths: Dict[str, str] = {}
    per_episode_anchor_updates: Dict[str, Any] = {}
    for ep_id, incoming in episode_baselines.items():
        incoming_provenance = _baseline_provenance(incoming)
        runtime_path = _runtime_episode_baseline_path(
            stage_baseline_cfg,
            signature,
            ep_id,
            runtime_record_id,
        )
        runtime_metadata = {
            "baseline_kind": "episode_runtime",
            "signature": dict(signature),
            "judge_model": str(signature.get("judge_model") or ""),
            "judge_model_source": str(signature.get("judge_model_source") or ""),
            "judge_base_url": str(signature.get("judge_base_url") or ""),
            "dataset_path": str(signature.get("dataset_path") or ""),
            "episode_id": str(ep_id),
            "runtime_record_id": str(
                runtime_record_id or signature.get("signature") or ""
            ),
            "source_export_count": int(
                (episode_stats.get("episode_export_counts") or {}).get(str(ep_id), 0)
            ),
            "source_record_count": int(
                (episode_stats.get("episode_record_counts") or {}).get(str(ep_id), 0)
            ),
            "baseline_entry_count": len(incoming),
            "total_samples": _baseline_total_samples(incoming),
            "formal_valid": incoming_provenance["formal_anchor_count"] > 0,
            **incoming_provenance,
            "recorded_at": _utc_now_iso(),
        }
        estimator.write(incoming, runtime_path, metadata=runtime_metadata)
        runtime_paths[str(ep_id)] = str(runtime_path)

        output_path = _episode_baseline_path(stage_baseline_cfg, signature, ep_id)
        existing = (
            _load_validated_stage_baselines(
                output_path,
                signature,
                episode_scope=True,
            )
            if merge_existing and output_path.exists()
            else {}
        )
        merged = StageBaselineEstimator.merge_baseline_maps(existing, incoming)
        merged_provenance = _baseline_provenance(merged)
        expected_seeds = {
            int(value)
            for value in signature.get(
                "calibration_seeds",
                signature.get("seeds", []),
            )
        }
        missing_seed_ids = sorted(
            expected_seeds - set(merged_provenance["seed_ids"])
        )
        unexpected_seed_ids = sorted(
            set(merged_provenance["seed_ids"]) - expected_seeds
        )
        formal_reasons: List[str] = []
        if missing_seed_ids:
            formal_reasons.append("incomplete_calibration_seed_coverage")
        if unexpected_seed_ids:
            formal_reasons.append("unexpected_calibration_seed_coverage")
        if merged_provenance["formal_anchor_count"] <= 0:
            formal_reasons.append("no_formal_anchor")
        existing_entry_count = len(existing)
        incoming_entry_count = len(incoming)
        anchor_update = _anchor_update_summary(existing, incoming, merged)
        metadata = {
            "baseline_kind": "episode_aggregate",
            "signature": dict(signature),
            "judge_model": str(signature.get("judge_model") or ""),
            "judge_model_source": str(signature.get("judge_model_source") or ""),
            "judge_base_url": str(signature.get("judge_base_url") or ""),
            "dataset_path": str(signature.get("dataset_path") or ""),
            "episode_id": str(ep_id),
            "incoming_runtime_baseline_path": str(runtime_path),
            "source_export_count": int(
                (episode_stats.get("episode_export_counts") or {}).get(str(ep_id), 0)
            ),
            "source_record_count": int(
                (episode_stats.get("episode_record_counts") or {}).get(str(ep_id), 0)
            ),
            "previous_baseline_entry_count": existing_entry_count,
            "previous_total_samples": _baseline_total_samples(existing),
            "incoming_baseline_entry_count": incoming_entry_count,
            "incoming_total_samples": _baseline_total_samples(incoming),
            "baseline_entry_count": len(merged),
            "merged_total_samples": _baseline_total_samples(merged),
            "anchor_update": anchor_update,
            "merge_method": (
                "sample_weighted_summary_merge" if existing else "exact_run_median"
            ),
            "expected_calibration_seeds": sorted(expected_seeds),
            "missing_seed_ids": missing_seed_ids,
            "unexpected_seed_ids": unexpected_seed_ids,
            "formal_valid": not formal_reasons,
            "formal_missing_reasons": formal_reasons,
            **merged_provenance,
            "updated_at": _utc_now_iso(),
        }
        estimator.write(merged, output_path, metadata=metadata)
        write_json(output_path.with_suffix(".manifest.json"), metadata)
        written_paths[str(ep_id)] = str(output_path)
        per_episode_anchor_updates[str(ep_id)] = anchor_update

    composed_path = compose_episode_aggregate_baseline(
        stage_baseline_cfg=stage_baseline_cfg,
        signature=signature,
        episode_ids=signature.get("episode_ids") or (),
    )
    composed_baselines = (
        _load_validated_stage_baselines(
            composed_path,
            signature,
            episode_scope=True,
        )
        if composed_path is not None and composed_path.exists()
        else {}
    )
    return {
        "judge_model": str(signature.get("judge_model") or ""),
        "judge_baseline_root": str(
            resolve_judge_baseline_root(stage_baseline_cfg, signature)
        ),
        "runtime_root": str(
            resolve_runtime_baseline_root(stage_baseline_cfg, signature)
        ),
        "statistics_root": str(
            resolve_statistics_baseline_root(stage_baseline_cfg, signature)
        ),
        "episode_aggregate_root": str(
            resolve_episode_aggregate_root(stage_baseline_cfg, signature)
        ),
        "episode_runtime_paths": runtime_paths,
        "episode_baseline_paths": written_paths,
        "episode_aggregate_composed_path": str(composed_path) if composed_path else None,
        "episode_aggregate_count": len(written_paths),
        "per_episode_anchor_updates": per_episode_anchor_updates,
        "composed_anchor_count": len(composed_baselines),
        "composed_anchors": _anchor_records(composed_baselines),
    }


def build_stage_baseline_manifest(
    *,
    baseline_path: Path,
    export_paths: Sequence[Path],
    baselines: Mapping[Tuple[str, int, str], Any],
    clean_specs: Sequence[PerturbationSpec],
    signature: Optional[Mapping[str, Any]] = None,
    persistent_path: Optional[Path] = None,
    latest_alias_path: Optional[Path] = None,
    preferred_path: Optional[Path] = None,
) -> Dict[str, Any]:
    anchor_groups = {
        (family, stage) for family, stage, _modality in baselines.keys()
    }
    manifest = {
        "baseline_path": str(baseline_path),
        "preferred_baseline_path": str(preferred_path or baseline_path),
        "persistent_baseline_path": str(persistent_path) if persistent_path else None,
        "latest_alias_path": str(latest_alias_path) if latest_alias_path else None,
        "clean_spec_tags": [spec.tag() for spec in clean_specs],
        "export_file_count": len(export_paths),
        "anchor_group_count": len(anchor_groups),
        "baseline_entry_count": len(baselines),
    }
    if signature:
        manifest["signature"] = dict(signature)
    return manifest

