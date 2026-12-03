"""Calibrate stage baselines from validated clean rollout evidence."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence
import json
import logging

from habitat_llm.evaluation.perturbation import PerturbationSpec
from habitat_llm.evaluation.stage_baseline import (
    STAGE_BASELINE_ALIGNMENT_SCOPE,
    StageBaselineEstimator,
)
from habitat_llm.evaluation.stage_baseline import (
    DEFAULT_FORMAL_MIN_TRAJECTORIES,
    DEFAULT_FORMAL_MIN_TRANSITIONS,
)

from habitat_llm.evaluation.exports.io import (write_json)
from habitat_llm.evaluation.experiments.calibration.baseline_identity import (build_stage_baseline_signature)
from habitat_llm.evaluation.experiments.calibration.baseline_store import (
    _anchor_records,
    _baseline_total_samples,
    _calibration_completeness,
    _episode_aggregate_cfg,
    _utc_now_iso,
    build_stage_baseline_manifest,
    resolve_persistent_hash_baseline_path,
    resolve_stage_baseline_evidence_store,
    resolve_statistics_baseline_root,
    update_episode_aggregated_baselines,
)
from habitat_llm.evaluation.experiments.configuration import (
    _stage_baseline_support_config,
    resolve_baseline_output_path,
    resolve_stage_baseline_seed_lifecycle,
)
from habitat_llm.evaluation.experiments.rollout_artifacts import (
    collect_critic_export_provenance,
    collect_critic_exports,
)

logger = logging.getLogger(__name__)


def update_episode_aggregate_from_clean_spec(
    *,
    resilience_output_dir: Path,
    resilience_cfg: Mapping[str, Any],
    clean_spec: PerturbationSpec,
    config: Optional[Mapping[str, Any]] = None,
    clean_specs_for_signature: Optional[Sequence[PerturbationSpec]] = None,
) -> Dict[str, Any]:
    """Incrementally update persistent per-episode baselines after one clean pass.

    A clean spec normally represents one full traversal of the configured
    ``episode_ids`` for a single seed. Updating here lets later clean seeds and
    perturbed specs consume the best available episode aggregate without waiting
    for the slower all-clean hash baseline.
    """
    stage_baseline_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    if not bool(_episode_aggregate_cfg(stage_baseline_cfg).get("enabled", True)):
        return {}

    export_paths = collect_critic_exports([clean_spec], resilience_output_dir)
    if not export_paths:
        logger.warning(
            "No critic exports found for clean spec %s; skipping episode aggregate update.",
            clean_spec.tag(),
        )
        return {}

    c_rec_cfg = resilience_cfg.get("c_rec", {}) or {}
    formal_cfg = _stage_baseline_support_config(stage_baseline_cfg)
    formal_min_trajectories = int(
        formal_cfg.get(
            "min_independent_trajectories",
            DEFAULT_FORMAL_MIN_TRAJECTORIES,
        )
    )
    formal_min_transitions = int(
        formal_cfg.get("min_transitions", DEFAULT_FORMAL_MIN_TRANSITIONS)
    )
    estimator = StageBaselineEstimator(
        tau_pln=float(c_rec_cfg.get("tau_pln", 0.1)),
        tau_per=float(c_rec_cfg.get("tau_per", 0.1)),
        tau_coord=float(c_rec_cfg.get("tau_coord", 0.1)),
        formal_min_trajectories=formal_min_trajectories,
        formal_min_transitions=formal_min_transitions,
        require_successful_clean=bool(formal_cfg.get("require_successful_clean", False)),
        allow_family_covariance_shrinkage=bool(
            formal_cfg.get("allow_family_covariance_shrinkage", False)
        ),
    )
    signature = build_stage_baseline_signature(
        config=config,
        resilience_cfg=resilience_cfg,
        clean_specs=clean_specs_for_signature or [clean_spec],
    )
    _baselines, episode_baselines, baseline_stats = (
        estimator.estimate_grouped_from_exports(
            export_paths,
            source_metadata=collect_critic_export_provenance(
                [clean_spec], resilience_output_dir
            ),
        )
    )
    if not episode_baselines:
        logger.warning(
            "No valid full-trajectory critic export for clean spec %s; "
            "skipping episode baseline update. Reasons: %s",
            clean_spec.tag(),
            baseline_stats.get("skipped_export_reasons", {}),
        )
        return {}
    manifest = update_episode_aggregated_baselines(
        estimator=estimator,
        episode_baselines=episode_baselines,
        episode_stats=baseline_stats,
        stage_baseline_cfg=stage_baseline_cfg,
        signature=signature,
        runtime_record_id=clean_spec.tag(),
    )
    if not manifest:
        return {}

    manifest.update(
        {
            "update_kind": "incremental_clean_spec",
            "clean_spec_tag": clean_spec.tag(),
            "source_export_count": len(export_paths),
            "source_export_paths": [str(path) for path in export_paths],
            "updated_episode_count": len(manifest.get("episode_baseline_paths") or {}),
            "updated_anchor_count": int(manifest.get("composed_anchor_count") or 0),
            "updated_at": _utc_now_iso(),
        }
    )
    logger.info(
        "Updated episode aggregate baseline from clean spec %s: %d export files, "
        "%d episode baselines -> %s",
        clean_spec.tag(),
        len(export_paths),
        len(episode_baselines),
        manifest.get("episode_aggregate_composed_path"),
    )
    return manifest


def _generate_cumulative_stage_baseline(
    *,
    base_results_dir: Path,
    resilience_output_dir: Path,
    resilience_cfg: Mapping[str, Any],
    clean_specs: Sequence[PerturbationSpec],
    config: Optional[Mapping[str, Any]],
) -> Optional[Path]:
    """Ingest clean evidence and refit one immutable snapshot from all evidence."""

    stage_baseline_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    signature = build_stage_baseline_signature(
        config=config,
        resilience_cfg=resilience_cfg,
        clean_specs=clean_specs,
    )
    store = resolve_stage_baseline_evidence_store(stage_baseline_cfg, signature)
    store.ensure_contract()
    prior_path = store.latest_snapshot()
    prior_baseline_id = ""
    if prior_path is not None:
        with open(prior_path, "r", encoding="utf-8") as handle:
            prior_baseline_id = str(
                (json.load(handle).get("metadata") or {}).get("baseline_id") or ""
            )

    current_exports = collect_critic_exports(clean_specs, resilience_output_dir)
    current_metadata = collect_critic_export_provenance(
        clean_specs, resilience_output_dir
    )
    for path in current_exports:
        resolved = str(path.resolve())
        metadata = current_metadata.setdefault(resolved, {})
        metadata.update(
            {
                "reward_shaper_valid": bool(
                    signature.get("reward_shaper_valid", False)
                ),
                "critic_lifecycle_valid": bool(
                    signature.get("critic_lifecycle_valid", False)
                ),
                "state_encoder_id": str(signature.get("state_encoder_id") or ""),
                "value_checkpoint_id": str(
                    signature.get("value_checkpoint_id") or ""
                ),
                "judge_model": str(signature.get("judge_model") or ""),
            }
        )
    ingest = store.ingest_exports(
        current_exports,
        source_metadata=current_metadata,
    )
    if not ingest["accepted_count"] and prior_path is not None:
        manifest = {
            "baseline_kind": "cumulative_evidence_snapshot_reused",
            "baseline_contract_id": store.contract_id,
            "stage_baseline_id": prior_baseline_id,
            "preferred_path": str(prior_path),
            "parent_baseline_id": prior_baseline_id,
            "ingest": ingest,
            "created_at": _utc_now_iso(),
        }
        write_json(
            resolve_baseline_output_path(base_results_dir, resilience_cfg).with_name(
                "stage_baseline_manifest.json"
            ),
            manifest,
        )
        return prior_path

    episode_ids = [str(value) for value in signature.get("episode_ids", [])]
    evidence_paths, evidence_metadata, evidence_records = store.estimator_inputs()
    if not evidence_paths:
        logger.warning(
            "No compatible successful clean evidence exists for StageBaseline "
            "contract %s.",
            store.contract_id,
        )
        return None

    c_rec_cfg = resilience_cfg.get("c_rec", {}) or {}
    formal_cfg = _stage_baseline_support_config(stage_baseline_cfg)
    formal_min_trajectories = int(
        formal_cfg.get(
            "min_independent_trajectories",
            DEFAULT_FORMAL_MIN_TRAJECTORIES,
        )
    )
    formal_min_transitions = int(
        formal_cfg.get("min_transitions", DEFAULT_FORMAL_MIN_TRANSITIONS)
    )
    estimator = StageBaselineEstimator(
        tau_pln=float(c_rec_cfg.get("tau_pln", 0.1)),
        tau_per=float(c_rec_cfg.get("tau_per", 0.1)),
        tau_coord=float(c_rec_cfg.get("tau_coord", 0.1)),
        formal_min_trajectories=formal_min_trajectories,
        formal_min_transitions=formal_min_transitions,
        require_successful_clean=bool(
            formal_cfg.get("require_successful_clean", False)
        ),
        allow_family_covariance_shrinkage=bool(
            formal_cfg.get("allow_family_covariance_shrinkage", False)
        ),
    )
    baselines, _episode_baselines, estimator_stats = (
        estimator.estimate_grouped_from_exports(
            evidence_paths,
            source_metadata=evidence_metadata,
        )
    )
    if not baselines:
        logger.warning(
            "Cumulative StageBaseline refit rejected all evidence for contract %s: %s",
            store.contract_id,
            estimator_stats.get("skipped_export_reasons", {}),
        )
        return prior_path

    lifecycle = resolve_stage_baseline_seed_lifecycle(resilience_cfg)
    initial_seeds = set(int(value) for value in lifecycle["calibration_seeds"])
    observed_pairs = {
        (str(record.episode_id), int(record.seed)) for record in evidence_records
    }
    expected_pairs = {
        (episode_id, seed)
        for episode_id in episode_ids
        for seed in initial_seeds
    }
    missing_pairs = sorted(expected_pairs - observed_pairs)
    episode_support: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"trajectories": 0, "transitions": 0}
    )
    for record in evidence_records:
        support = episode_support[str(record.episode_id)]
        support["trajectories"] += 1
        support["transitions"] += int(record.total_transitions)
    available_episode_ids = sorted(episode_support)
    calibration = {
        "baseline_available": bool(baselines),
        "expected_episode_ids": episode_ids,
        "initial_calibration_seeds": sorted(initial_seeds),
        "observed_seed_map": store.evidence_seed_map(episode_ids),
        "missing_initial_trajectories": [
            {"episode_id": episode_id, "seed": seed}
            for episode_id, seed in missing_pairs
        ],
        "evidence_count": len(evidence_records),
        "evidence_ids": sorted(record.evidence_id for record in evidence_records),
        "episode_support": {
            episode_id: dict(support)
            for episode_id, support in sorted(episode_support.items())
        },
        "available_episode_ids": available_episode_ids,
    }
    configured_output = resolve_baseline_output_path(base_results_dir, resilience_cfg)
    output_path = configured_output
    if output_path.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = output_path.with_name(
            f"{output_path.stem}__snapshot-{timestamp}{output_path.suffix}"
        )
    metadata = {
        "baseline_kind": "cumulative_evidence_snapshot",
        "signature": signature,
        "baseline_contract_id": store.contract_id,
        "stage_baseline_parent_id": prior_baseline_id or None,
        "state_encoder_id": str(signature.get("state_encoder_id") or ""),
        "value_checkpoint_id": str(signature.get("value_checkpoint_id") or ""),
        "value_checkpoint_ids": sorted(
            {
                str(record.value_checkpoint_id)
                for record in evidence_records
                if record.value_checkpoint_id
            }
        ),
        "value_network_alignment_role": "fixed_reference" if signature.get("alignment_scope") == "frozen_critic" else "diagnostic_only",
        "alignment_scope": signature.get("alignment_scope", STAGE_BASELINE_ALIGNMENT_SCOPE),
        "judge_model": str(signature.get("judge_model") or ""),
        "reward_shaper_valid": bool(signature.get("reward_shaper_valid", False)),
        "critic_lifecycle_valid": bool(
            signature.get("critic_lifecycle_valid", False)
        ),
        "estimator_stats": estimator_stats,
        "calibration": calibration,
        "baseline_available": True,
        "source_hashes": sorted(record.source_hash for record in evidence_records),
        "evidence_ids": calibration["evidence_ids"],
        "baseline_entry_count": len(baselines),
        "total_samples": _baseline_total_samples(baselines),
        "anchors": _anchor_records(baselines),
        "successful_episode_ids": available_episode_ids,
        "available_episode_ids": available_episode_ids,
        "excluded_evidence": list(ingest.get("excluded", [])),
        "conflicting_evidence": list(ingest.get("conflicts", [])),
        "created_at": _utc_now_iso(),
    }
    if signature.get("alignment_scope") == "frozen_critic":
        succeeded = estimator_stats.get("succeeded_trajectories", [])
        successful_pairs = {(str(item.get("episode_id")), int(item["seed"]))
                            for item in succeeded if item.get("seed") is not None}
        missing_successful = sorted(expected_pairs - successful_pairs)
        metadata["formal_valid"] = bool(
            signature.get("critic_lifecycle_valid") and signature.get("reward_shaper_valid")
            and not missing_successful
        )
        metadata["formal_missing_reasons"] = (["successful_calibration_grid_incomplete"] if missing_successful else [])
        metadata["calibration"]["missing_successful_trajectories"] = [
            {"episode_id": episode, "seed": seed} for episode, seed in missing_successful
        ]
        metadata["available_episode_ids"] = sorted({episode for episode, _ in successful_pairs})
    estimator.write(baselines, output_path, metadata=metadata)
    with open(output_path, "r", encoding="utf-8") as handle:
        written_metadata = dict(json.load(handle).get("metadata") or {})
    baseline_id = str(written_metadata.get("baseline_id") or "")
    metadata["baseline_available"] = True
    snapshot_path = store.publish_snapshot(
        output_path,
        baseline_id=baseline_id,
        metadata={
            **metadata,
            "ingest": ingest,
            "run_local_path": str(output_path),
        },
        update_latest=True,
    )
    manifest = {
        **metadata,
        "stage_baseline_id": baseline_id,
        "preferred_path": str(snapshot_path),
        "run_local_path": str(output_path),
        "ingest": ingest,
        "source_export_paths": [str(path) for path in current_exports],
    }
    write_json(output_path.with_name("stage_baseline_manifest.json"), manifest)
    logger.info(
        "Materialized cumulative StageBaseline %s from %d evidence trajectories "
        "(%d newly accepted) -> %s",
        baseline_id,
        len(evidence_records),
        int(ingest["accepted_count"]),
        snapshot_path,
    )
    return snapshot_path


def generate_stage_baseline(
    *,
    base_results_dir: Path,
    resilience_output_dir: Path,
    resilience_cfg: Mapping[str, Any],
    clean_specs: Sequence[PerturbationSpec],
    config: Optional[Mapping[str, Any]] = None,
    update_episode_aggregate: bool = True,
) -> Optional[Path]:
    stage_baseline_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    if bool(stage_baseline_cfg.get("evidence_store_enabled", True)):
        return _generate_cumulative_stage_baseline(
            base_results_dir=base_results_dir,
            resilience_output_dir=resilience_output_dir,
            resilience_cfg=resilience_cfg,
            clean_specs=clean_specs,
            config=config,
        )
    if not clean_specs:
        logger.warning(
            "Stage baseline generation requested but no clean specs were run."
        )
        return None

    export_paths = collect_critic_exports(clean_specs, resilience_output_dir)
    if not export_paths:
        logger.warning(
            "No critic exports found under clean specs; skipping stage baseline generation."
        )
        return None

    c_rec_cfg = resilience_cfg.get("c_rec", {}) or {}
    formal_cfg = _stage_baseline_support_config(stage_baseline_cfg)
    estimator = StageBaselineEstimator(
        tau_pln=float(c_rec_cfg.get("tau_pln", 0.1)),
        tau_per=float(c_rec_cfg.get("tau_per", 0.1)),
        tau_coord=float(c_rec_cfg.get("tau_coord", 0.1)),
        formal_min_trajectories=int(
            formal_cfg.get("min_independent_trajectories", DEFAULT_FORMAL_MIN_TRAJECTORIES)
        ),
        formal_min_transitions=int(
            formal_cfg.get("min_transitions", DEFAULT_FORMAL_MIN_TRANSITIONS)
        ),
        require_successful_clean=bool(formal_cfg.get("require_successful_clean", False)),
        allow_family_covariance_shrinkage=bool(
            formal_cfg.get("allow_family_covariance_shrinkage", False)
        ),
    )
    signature = build_stage_baseline_signature(
        config=config,
        resilience_cfg=resilience_cfg,
        clean_specs=clean_specs,
    )
    baselines, episode_baselines, baseline_stats = estimator.estimate_grouped_from_exports(
        export_paths,
        source_metadata=collect_critic_export_provenance(
            clean_specs, resilience_output_dir
        ),
    )
    if not baselines:
        logger.warning(
            "No StageBaseline was generated because every clean critic export "
            "failed the full-trajectory contract or had no usable trajectory. "
            "Reasons: %s",
            baseline_stats.get("skipped_export_reasons", {}),
        )
        return None
    calibration = _calibration_completeness(
        signature=signature,
        baselines=baselines,
        estimator_stats=baseline_stats,
    )
    common_metadata = {
        "signature": signature,
        "estimator_stats": baseline_stats,
        "calibration": calibration,
        "formal_valid": bool(calibration["formal_valid"]),
        "formal_missing_reasons": list(calibration["formal_missing_reasons"]),
        "source_hashes": list(calibration["source_hashes"]),
    }
    configured_output_path = resolve_baseline_output_path(
        base_results_dir, resilience_cfg
    )
    output_path = configured_output_path
    if output_path.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = output_path.with_name(
            f"{output_path.stem}__calibration-{timestamp}{output_path.suffix}"
        )
        logger.warning(
            "Preserving immutable run-local StageBaseline %s; writing the "
            "new calibration to %s",
            configured_output_path,
            output_path,
        )
    estimator.write(
        baselines,
        output_path,
        metadata={
            "baseline_kind": "hash_run_local",
            **common_metadata,
        },
    )

    with open(output_path, "r", encoding="utf-8") as handle:
        current_baseline_id = str(
            (json.load(handle).get("metadata") or {}).get("baseline_id") or ""
        )

    persistent_path: Optional[Path] = None
    latest_alias_path: Optional[Path] = None
    preferred_path = output_path
    persistence_status: Dict[str, Any] = {
        "canonical_path": None,
        "written_path": None,
        "reused": False,
        "conflict": False,
        "formal_calibration": bool(calibration["formal_valid"]),
    }
    if bool(stage_baseline_cfg.get("write_persistent_copy", True)):
        canonical_persistent_path = resolve_persistent_hash_baseline_path(
            stage_baseline_cfg,
            signature,
        )
        persistence_status["canonical_path"] = str(canonical_persistent_path)
        if not canonical_persistent_path.exists():
            persistent_path = canonical_persistent_path
        else:
            with open(canonical_persistent_path, "r", encoding="utf-8") as handle:
                existing_baseline_id = str(
                    (json.load(handle).get("metadata") or {}).get("baseline_id")
                    or ""
                )
            if existing_baseline_id == current_baseline_id:
                persistent_path = canonical_persistent_path
                persistence_status["reused"] = True
            else:
                persistence_status["conflict"] = True
                persistent_path = canonical_persistent_path.with_name(
                    f"{canonical_persistent_path.stem}__baseline-"
                    f"{current_baseline_id[:12]}{canonical_persistent_path.suffix}"
                )
                logger.warning(
                    "Preserving immutable persistent StageBaseline %s; "
                    "writing the distinct calibration to %s",
                    canonical_persistent_path,
                    persistent_path,
                )
        if not persistence_status["reused"]:
            if persistent_path.exists():
                with open(persistent_path, "r", encoding="utf-8") as handle:
                    stored_baseline_id = str(
                        (json.load(handle).get("metadata") or {}).get("baseline_id")
                        or ""
                    )
                if stored_baseline_id != current_baseline_id:
                    timestamp = datetime.now(timezone.utc).strftime(
                        "%Y%m%dT%H%M%S%fZ"
                    )
                    persistent_path = persistent_path.with_name(
                        f"{persistent_path.stem}__{timestamp}{persistent_path.suffix}"
                    )
            if not persistent_path.exists():
                estimator.write(
                    baselines,
                    persistent_path,
                    metadata={
                        "baseline_kind": "hash_persistent",
                        **common_metadata,
                    },
                )
        persistence_status["written_path"] = str(persistent_path)
        latest_alias = str(
            stage_baseline_cfg.get("latest_alias", "stage_baseline_latest.json")
        ).strip()
        if latest_alias:
            latest_alias_path = (
                resolve_statistics_baseline_root(stage_baseline_cfg, signature)
                / latest_alias
            )
            estimator.write(
                baselines,
                latest_alias_path,
                metadata={
                    "baseline_kind": "latest_alias",
                    **common_metadata,
                },
            )

    episode_aggregate_manifest: Dict[str, Any] = {}
    if update_episode_aggregate:
        episode_aggregate_manifest = update_episode_aggregated_baselines(
            estimator=estimator,
            episode_baselines=episode_baselines,
            episode_stats=baseline_stats,
            stage_baseline_cfg=stage_baseline_cfg,
            signature=signature,
            runtime_record_id=f"clean_batch_{signature.get('signature', '')}",
        )
    else:
        episode_aggregate_manifest = {
            "update_skipped": True,
            "skip_reason": "incremental_clean_spec_updates_already_applied",
        }

    manifest = build_stage_baseline_manifest(
        baseline_path=output_path,
        export_paths=export_paths,
        baselines=baselines,
        clean_specs=clean_specs,
        signature=signature,
        persistent_path=persistent_path,
        latest_alias_path=latest_alias_path,
        preferred_path=preferred_path,
    )
    manifest["calibration"] = calibration
    manifest["formal_valid"] = bool(calibration["formal_valid"])
    manifest["formal_missing_reasons"] = list(
        calibration["formal_missing_reasons"]
    )
    manifest["persistence"] = persistence_status
    if episode_aggregate_manifest:
        manifest["episode_aggregate"] = episode_aggregate_manifest
    manifest_path = output_path.with_name("stage_baseline_manifest.json")
    write_json(manifest_path, manifest)
    if persistent_path is not None:
        write_json(persistent_path.with_suffix(".manifest.json"), manifest)

    logger.info(
        "Generated stage baseline from %d export files (%d anchor groups, %d entries) -> %s",
        len(export_paths),
        manifest["anchor_group_count"],
        len(baselines),
        preferred_path,
    )
    return preferred_path

