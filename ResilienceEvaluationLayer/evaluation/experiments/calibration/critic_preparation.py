"""Prepare and freeze Critic assets; simulator execution is supplied by the caller."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping
from omegaconf import DictConfig, OmegaConf
from habitat_llm.evaluation.critic.checkpoints import (
    checkpoint_component_id,
    value_checkpoint_status,
    value_target_signature,
    ensure_bootstrap_critic_components,
    preflight_reward_shaper,
    train_value_checkpoint_from_exports,
)
from habitat_llm.evaluation.perturbation import build_perturbation_spec_grid
from habitat_llm.evaluation.experiments.configuration import (resolve_persistent_baseline_dir)
from habitat_llm.evaluation.experiments.rollout_artifacts import (collect_critic_exports)
from habitat_llm.evaluation.experiments.execution.scheduler import (ExecutionSettings)

def _critic_config_mapping(config: DictConfig) -> Dict[str, Any]:
    node = OmegaConf.select(config, "evaluation.critic")
    if node is None:
        return {}
    resolved = OmegaConf.to_container(node, resolve=True)
    return dict(resolved) if isinstance(resolved, Mapping) else {}


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _set_critic_fields(config: DictConfig, values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        OmegaConf.update(
            config,
            f"evaluation.critic.{key}",
            value,
            merge=False,
            force_add=True,
        )


def _critic_phase_config(
    config: DictConfig,
    phase: str,
    lifecycle: Mapping[str, Any],
) -> DictConfig:
    phase_config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    _set_critic_fields(
        phase_config,
        {
            "phase": str(phase),
            "state_encoder_checkpoint": lifecycle.get(
                "state_encoder_checkpoint", ""
            ),
            "state_encoder_id": lifecycle.get("state_encoder_id", ""),
            "value_checkpoint": lifecycle.get("value_checkpoint", ""),
            "value_checkpoint_id": lifecycle.get("value_checkpoint_id", ""),
            "freeze_state_encoder": True,
            "update_value_network": False,
            "save_checkpoints": False,
            "require_component_checkpoints": bool(
                lifecycle.get("state_encoder_checkpoint")
                and lifecycle.get("value_checkpoint")
            ),
            "reward_shaper_valid": bool(
                lifecycle.get("reward_shaper_valid", False)
            ),
            "critic_lifecycle_valid": bool(lifecycle.get("valid", False)),
        },
    )
    return phase_config


def _prepare_critic_lifecycle(
    config: DictConfig,
    *,
    resilience_cfg: Mapping[str, Any],
    resilience_dir: Path,
    experiment_seed: int,
    execution_settings: ExecutionSettings,
    run_batch: Any,
    resolve_episode_ids: Any,
    allow_training: bool = True,
    require_valid: bool = False,
) -> Dict[str, Any]:
    """Preflight the Judge and materialize shared/frozen critic components."""

    critic_cfg = _critic_config_mapping(config)
    if not critic_cfg or not critic_cfg.get("enabled", True):
        if require_valid:
            raise ValueError("Formal resilience evaluation requires an enabled Critic")
        lifecycle = {
            "valid": False,
            "reason": "critic_config_missing",
            "reward_shaper_valid": False,
        }
        _set_critic_fields(
            config,
            {
                "critic_lifecycle_valid": False,
                "reward_shaper_valid": False,
            },
        )
        return lifecycle

    judge_model = str(
        critic_cfg.get("llm_model")
        or OmegaConf.select(config, "evaluation.planner.plan_config.llm.model")
        or "unconfigured-judge"
    )
    preflight = preflight_reward_shaper(critic_cfg)
    stage_cfg = dict(resilience_cfg.get("stage_baseline", {}) or {})
    model_root = resolve_persistent_baseline_dir(stage_cfg) / "_critic_components"
    lifecycle_cfg = dict(critic_cfg.get("lifecycle", {}) or {})
    if require_valid and not preflight.get("valid", False):
        raise ValueError(f"Judge preflight failed: {preflight.get('reason')}")
    if not allow_training or (
        critic_cfg.get("state_encoder_checkpoint") and critic_cfg.get("value_checkpoint")
    ):
        state_path = str(critic_cfg.get("state_encoder_checkpoint") or "")
        value_path = str(critic_cfg.get("value_checkpoint") or "")
        if not state_path or not value_path:
            raise ValueError("Evaluation requires prepared state_encoder_checkpoint and value_checkpoint")
        state_id = checkpoint_component_id(state_path, "state_encoder")
        status = value_checkpoint_status(value_path, state_encoder_id=state_id, judge_model=judge_model, target_signature=value_target_signature(critic_cfg))
        if not status["valid"]:
            raise ValueError(f"Prepared Value checkpoint failed validation: {status['reason']}")
        bootstrap = {"state_encoder_checkpoint": state_path, "bootstrap_value_checkpoint": value_path,
                     "bootstrap_value_checkpoint_id": status["value_checkpoint_id"]}
    else:
        bootstrap = ensure_bootstrap_critic_components(
            critic_cfg,
            model_root=model_root,
            judge_model=judge_model,
        )
    state_path = str(
        critic_cfg.get("state_encoder_checkpoint")
        or bootstrap["state_encoder_checkpoint"]
    )
    state_id = checkpoint_component_id(state_path, "state_encoder")

    explicit_value_path = str(critic_cfg.get("value_checkpoint") or "")
    explicit_value_id = checkpoint_component_id(
        explicit_value_path, "value_network"
    )
    training_manifest: Dict[str, Any] = {}
    value_path = explicit_value_path
    value_id = explicit_value_id
    explicit_status = value_checkpoint_status(
        explicit_value_path, state_encoder_id=state_id, judge_model=judge_model,
        target_signature=value_target_signature(critic_cfg)
    )
    value_trained = bool(explicit_status["valid"])
    if explicit_value_path and not value_trained:
        raise ValueError(f"Explicit Value checkpoint failed validation: {explicit_status['reason']}")

    lifecycle_cfg = dict(critic_cfg.get("lifecycle", {}) or {})
    seed_cfg = dict(stage_cfg.get("seed_lifecycle", {}) or {})
    training_seeds = [
        int(value)
        for value in lifecycle_cfg.get(
            "training_seeds",
            seed_cfg.get("critic_training_seeds", [100, 101, 102]),
        )
    ]
    if require_valid:
        comparison_seeds = set(seed_cfg.get("initial_calibration_seeds", [0, 1, 2]))
        comparison_seeds.update(seed_cfg.get("evaluation_seeds", [0, 1, 2]))
        if set(training_seeds) & {int(seed) for seed in comparison_seeds}:
            raise ValueError("Value training seeds must be disjoint from calibration/evaluation seeds")
    training_identity = {
        "training_protocol_version": 2,
        "reference_planner_signature": hashlib.sha256(json.dumps(
            OmegaConf.to_container(
                OmegaConf.select(config, "evaluation.planner", default=OmegaConf.create({})),
                resolve=True,
            ), sort_keys=True, default=str,
        ).encode("utf-8")).hexdigest(),
        "judge_model": judge_model,
        "judge_base_url": str(critic_cfg.get("llm_base_url") or ""),
        "state_encoder_id": state_id,
        "dataset_path": str(OmegaConf.select(config, "habitat.dataset.data_path") or ""),
        "training_seeds": training_seeds,
        "episode_ids": sorted(str(value) for value in resolve_episode_ids(config)),
        "dataset_content_hash": _file_sha256(str(OmegaConf.select(config, "habitat.dataset.data_path"))),
        "value_training_epochs": lifecycle_cfg.get("value_training_epochs", 20),
        "value_training_batch_size": lifecycle_cfg.get("value_training_batch_size", 256),
        "value_lr": critic_cfg.get("value_lr", 1.0e-3),
        "dropout_rate": critic_cfg.get("dropout_rate", 0.1),
        "value_hidden_dims": critic_cfg.get("value_hidden_dims", [256, 128, 64]),
        "gamma": critic_cfg.get("gamma", 0.99),
        "gae_lambda": critic_cfg.get("gae_lambda", 0.95),
        "shaping_weight": critic_cfg.get("shaping_weight", 0.0),
        "reward_shaper_json_mode": critic_cfg.get("reward_shaper_json_mode"),
        "call_on_planning_steps": critic_cfg.get("call_on_planning_steps"),
        "llm_call_frequency": critic_cfg.get("llm_call_frequency"),
        "planning_step_window": critic_cfg.get("planning_step_window", {}),
        "evaluate_on_rebound": critic_cfg.get("evaluate_on_rebound"),
    }
    training_key = hashlib.sha256(
        json.dumps(training_identity, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    trained_path = (
        model_root
        / "value_network"
        / re.sub(r"[^A-Za-z0-9_.-]+", "-", judge_model)
        / training_key
        / "value_network.pt"
    )

    if not value_path and trained_path.exists():
        value_path = str(trained_path)
        value_id = checkpoint_component_id(value_path, "value_network")
        cached_status = value_checkpoint_status(value_path, state_encoder_id=state_id, judge_model=judge_model, target_signature=value_target_signature(critic_cfg))
        value_trained = bool(cached_status["valid"])
        if not value_trained:
            raise ValueError(f"Cached Value checkpoint failed validation: {cached_status['reason']}")
        training_manifest = {
            "reused": True,
            "value_checkpoint": value_path,
            "value_checkpoint_id": value_id,
        }
    elif not value_path and allow_training and bool(preflight.get("valid", False)):
        training_cfg = dict(resilience_cfg)
        training_cfg["perturbations"] = [str(stage_cfg.get("clean_tag", "clean"))]
        training_cfg["seeds"] = training_seeds
        training_specs = build_perturbation_spec_grid(training_cfg)
        training_config = OmegaConf.create(
            OmegaConf.to_container(config, resolve=False)
        )
        _set_critic_fields(
            training_config,
            {
                "phase": "training_collect",
                "state_encoder_checkpoint": state_path,
                "state_encoder_id": state_id,
                "value_checkpoint": bootstrap["bootstrap_value_checkpoint"],
                "value_checkpoint_id": bootstrap[
                    "bootstrap_value_checkpoint_id"
                ],
                "freeze_state_encoder": True,
                "update_value_network": False,
                "save_checkpoints": False,
                "require_component_checkpoints": True,
                "reward_shaper_valid": True,
                "critic_lifecycle_valid": False,
                "analysis_export_include_reward_fields": True,
            },
        )
        training_dir = resilience_dir / "critic_training"
        training_dir.mkdir(parents=True, exist_ok=True)
        successful_training_specs, _ = run_batch(
            training_config,
            training_specs,
            training_dir,
            None,
            experiment_seed,
            execution_settings,
        )
        training_exports = collect_critic_exports(
            successful_training_specs, training_dir
        )
        training_manifest = train_value_checkpoint_from_exports(
            critic_cfg,
            training_exports,
            bootstrap_checkpoint=Path(bootstrap["bootstrap_value_checkpoint"]),
            output_path=trained_path,
            judge_model=judge_model,
            state_encoder_id=state_id,
        )
        if bool(training_manifest.get("valid", False)):
            value_path = str(training_manifest["value_checkpoint"])
            value_id = str(training_manifest["value_checkpoint_id"])
            value_trained = True

    lifecycle_valid = bool(
        preflight.get("valid", False)
        and state_id
        and value_id
        and value_trained
    )
    if not value_path:
        # If training is unavailable, workers use the deterministic bootstrap
        # checkpoint and keep that fact as provenance.
        value_path = bootstrap["bootstrap_value_checkpoint"]
        value_id = bootstrap["bootstrap_value_checkpoint_id"]
    lifecycle = {
        "valid": lifecycle_valid,
        "judge_model": judge_model,
        "state_encoder_checkpoint": state_path,
        "state_encoder_id": state_id,
        "value_checkpoint": value_path,
        "value_checkpoint_id": value_id,
        "value_checkpoint_trained": value_trained,
        "reward_shaper_valid": bool(preflight.get("valid", False)),
        "reward_shaper_preflight": preflight,
        "value_training": training_manifest,
        "training_identity": training_identity,
        "training_episode_ids": resolve_episode_ids(config),
        "checkpoint_file_hashes_before": {
            "state_encoder": _file_sha256(state_path),
            "value_network": _file_sha256(value_path),
        },
    }
    _set_critic_fields(
        config,
        {
            "state_encoder_checkpoint": state_path,
            "state_encoder_id": state_id,
            "value_checkpoint": value_path,
            "value_checkpoint_id": value_id,
            "freeze_state_encoder": True,
            "update_value_network": False,
            "require_component_checkpoints": True,
            "reward_shaper_valid": bool(preflight.get("valid", False)),
            "critic_lifecycle_valid": lifecycle_valid,
        },
    )
    (resilience_dir / "critic_lifecycle.json").write_text(
        json.dumps(lifecycle, indent=2, default=str), encoding="utf-8"
    )
    if require_valid and not lifecycle_valid:
        raise ValueError("Critic preparation requires a valid Judge, encoder and trained Value checkpoint")
    return lifecycle


def _verify_critic_checkpoints(lifecycle: Dict[str, Any]) -> None:
    if not lifecycle.get("state_encoder_checkpoint") or not lifecycle.get(
        "value_checkpoint"
    ):
        lifecycle["checkpoint_hashes_unchanged"] = False
        lifecycle["valid"] = False
        lifecycle.setdefault("reason", "critic_component_checkpoint_missing")
        return
    before = dict(lifecycle.get("checkpoint_file_hashes_before") or {})
    after = {
        "state_encoder": _file_sha256(
            str(lifecycle.get("state_encoder_checkpoint") or "")
        ),
        "value_network": _file_sha256(
            str(lifecycle.get("value_checkpoint") or "")
        ),
    }
    lifecycle["checkpoint_file_hashes_after"] = after
    lifecycle["checkpoint_hashes_unchanged"] = before == after
    if before != after:
        lifecycle["valid"] = False
        lifecycle["reason"] = "critic_checkpoint_mutated_during_reference_or_evaluation"


