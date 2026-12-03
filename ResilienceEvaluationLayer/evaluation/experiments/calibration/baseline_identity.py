"""Stable policy, judge and dataset identities for baseline reuse."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
import hashlib
import json
import re

from habitat_llm.evaluation.critic.checkpoints import (checkpoint_component_id)
from habitat_llm.evaluation.critic.judges.reward_shaper import (
    REWARD_SHAPER_SCHEMA_VERSION,
    REWARD_SHAPER_SCORE_WEIGHTS,
)
from habitat_llm.evaluation.perturbation import PerturbationSpec
from habitat_llm.evaluation.stage_baseline import STAGE_BASELINE_ALIGNMENT_SCOPE
from habitat_llm.evaluation.stage_baseline import (
    DEFAULT_FORMAL_MIN_TRAJECTORIES,
    DEFAULT_FORMAL_MIN_TRANSITIONS,
    RECOVERY_FEATURE_VERSION,
    REBOUND_FORMULA_VERSION,
    STAGE_BASELINE_ESTIMATOR_VERSION,
    STAGE_BASELINE_SCHEMA_VERSION,
    STAGE_RESOLVER_VERSION,
)
from omegaconf import DictConfig, OmegaConf

from habitat_llm.evaluation.experiments.configuration import (
    _stage_baseline_support_config,
    habitat_llm_root,
    resolve_stage_baseline_seed_lifecycle,
)


def _slugify(value: Any, *, default: str = "na", max_len: int = 80) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._")
    if not text:
        return default
    return text[:max_len]


def _normalize_sequence(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _select_nested(mapping: Mapping[str, Any], path: Sequence[str], default: Any = None) -> Any:
    cursor: Any = mapping
    for key in path:
        if not isinstance(cursor, Mapping):
            return default
        cursor = cursor.get(key)
        if cursor is None:
            return default
    return cursor


def _identity_digest(payload: Any, *, length: int = 12) -> str:
    """Return a deterministic digest for resolved, JSON-compatible config data."""

    return hashlib.sha1(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:length]


def _planner_identity_labels(payload: Any) -> List[str]:
    """Collect human-readable planner implementation/model labels."""

    labels: set[str] = set()

    def _visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key) in {
                    "_target_",
                    "engine",
                    "llm_model",
                    "model_name",
                    "served_model_name",
                } and item not in (None, ""):
                    labels.add(str(item))
                else:
                    _visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _visit(item)

    _visit(payload)
    return sorted(labels)


def _configured_baseline_models(cfg_dict: Mapping[str, Any]) -> List[str]:
    labels: List[str] = []
    for key, value in sorted(cfg_dict.items(), key=lambda item: str(item[0])):
        if not isinstance(value, Mapping):
            continue
        baseline_model = value.get("baseline_model")
        if baseline_model not in (None, ""):
            labels.append(f"{key}:{baseline_model}")
    return labels


def _active_hydra_config_name() -> str:
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            return str(HydraConfig.get().job.config_name or "").strip()
    except (AttributeError, ImportError, RuntimeError, ValueError):
        pass
    return ""


def _resolve_evaluated_policy_identity(
    cfg_dict: Mapping[str, Any],
    resilience_cfg: Mapping[str, Any],
    stage_baseline_cfg: Mapping[str, Any],
) -> Dict[str, str]:
    """Fingerprint the evaluated policy and baseline-relevant resolved config.

    Storage/output paths and perturbation sampling axes are deliberately absent:
    they do not define the clean policy being calibrated. Planner prompts,
    generation settings, agent/world-model configuration, critic configuration,
    and the recovery estimator settings remain part of the identity.
    """

    evaluation_cfg = cfg_dict.get("evaluation")
    evaluation_cfg = evaluation_cfg if isinstance(evaluation_cfg, Mapping) else {}
    evaluation_agents = evaluation_cfg.get("agents")
    evaluation_agents = (
        evaluation_agents if isinstance(evaluation_agents, Mapping) else {}
    )
    planner_payload: Dict[str, Any] = {}
    if isinstance(evaluation_cfg.get("planner"), Mapping):
        planner_payload["centralized"] = evaluation_cfg["planner"]
    for agent_name, agent_cfg in sorted(
        evaluation_agents.items(), key=lambda item: str(item[0])
    ):
        if isinstance(agent_cfg, Mapping) and isinstance(
            agent_cfg.get("planner"), Mapping
        ):
            planner_payload[str(agent_name)] = agent_cfg["planner"]

    policy_payload = {
        "evaluation": {
            key: evaluation_cfg[key]
            for key in (
                "type",
                "planner",
                "agents",
                "replan_thresh",
                "max_episode_sim_steps",
                "context_evolve",
            )
            if key in evaluation_cfg
        },
        "agents": cfg_dict.get("agents", {}),
        "world_model": cfg_dict.get("world_model", {}),
        "agent_asymmetry": cfg_dict.get("agent_asymmetry"),
    }
    critic_identity = dict(evaluation_cfg.get("critic", {}) or {})
    for key in (
        "phase",
        "state_encoder_checkpoint",
        "state_encoder_id",
        "value_checkpoint",
        "value_checkpoint_id",
        "freeze_state_encoder",
        "update_value_network",
        "require_component_checkpoints",
        "reward_shaper_valid",
        "critic_lifecycle_valid",
        "save_checkpoints",
        "checkpoint_dir",
        "analysis_save_dir",
        "analysis_export_dir",
        "reward_shaper_log_dir",
        "debug_dir",
    ):
        critic_identity.pop(key, None)
    baseline_config_payload = {
        "policy": policy_payload,
        "critic": critic_identity,
        "metrics": evaluation_cfg.get("metrics", {}),
        "c_rec": resilience_cfg.get("c_rec", {}),
    }
    planner_digest = _identity_digest(planner_payload)
    policy_digest = _identity_digest(policy_payload)
    config_digest = _identity_digest(baseline_config_payload)

    explicit_planner = str(stage_baseline_cfg.get("planner_identity") or "").strip()
    planner_labels = _planner_identity_labels(planner_payload)
    planner_identity = explicit_planner or (
        "|".join(planner_labels) if planner_labels else f"planner-{planner_digest}"
    )
    explicit_policy = str(stage_baseline_cfg.get("policy_identity") or "").strip()
    policy_identity = explicit_policy or f"policy-{policy_digest}"
    explicit_config = str(stage_baseline_cfg.get("config_identity") or "").strip()
    hydra_config = _active_hydra_config_name()
    configured_models = _configured_baseline_models(cfg_dict)
    if explicit_config:
        config_identity = explicit_config
        config_identity_source = "resilience.stage_baseline.config_identity"
    elif hydra_config:
        config_identity = hydra_config
        config_identity_source = "hydra.job.config_name"
    elif configured_models:
        config_identity = "|".join(configured_models)
        config_identity_source = "suite.baseline_model"
    else:
        config_identity = f"resolved-{config_digest}"
        config_identity_source = "resolved_baseline_config"

    return {
        "planner_identity": planner_identity,
        "planner_config_signature": planner_digest,
        "evaluated_policy_identity": policy_identity,
        "evaluated_policy_signature": policy_digest,
        "config_identity": config_identity,
        "config_identity_source": config_identity_source,
        "baseline_config_signature": config_digest,
    }


def _resolve_judge_identity(
    cfg_dict: Mapping[str, Any],
    stage_baseline_cfg: Mapping[str, Any],
) -> Dict[str, str]:
    """Resolve the model that defines the reward scale calibrated by a baseline.

    ``evaluation.critic.llm_model`` is authoritative because it produces the
    online shaped reward. An explicit StageBaseline value is useful for configs
    that construct the critic dynamically, while the ADCA model is retained as
    analysis provenance.
    """
    explicit_model = str(stage_baseline_cfg.get("judge_model") or "").strip()
    critic_model = str(
        _select_nested(cfg_dict, ("evaluation", "critic", "llm_model"), "") or ""
    ).strip()
    adca_model = str(
        _select_nested(cfg_dict, ("evaluation", "adca", "llm_model"), "") or ""
    ).strip()
    if critic_model:
        if explicit_model and explicit_model.casefold() != critic_model.casefold():
            raise ValueError(
                "StageBaseline judge_model must match "
                "evaluation.critic.llm_model: "
                f"{explicit_model!r} != {critic_model!r}"
            )
        judge_model = critic_model
        source = "evaluation.critic.llm_model"
    elif explicit_model:
        judge_model = explicit_model
        source = "resilience.stage_baseline.judge_model_without_critic"
    elif adca_model:
        judge_model = adca_model
        source = "evaluation.adca.llm_model"
    else:
        judge_model = "unconfigured-judge"
        source = "fallback"

    explicit_base_url = str(stage_baseline_cfg.get("judge_base_url") or "").strip()
    critic_base_url = str(
        _select_nested(cfg_dict, ("evaluation", "critic", "llm_base_url"), "")
        or ""
    ).strip()
    adca_base_url = str(
        _select_nested(cfg_dict, ("evaluation", "adca", "llm_base_url"), "")
        or ""
    ).strip()
    if (
        critic_model
        and explicit_base_url
        and critic_base_url
        and explicit_base_url.rstrip("/").casefold()
        != critic_base_url.rstrip("/").casefold()
    ):
        raise ValueError(
            "StageBaseline judge_base_url must match the reward critic base URL: "
            f"{explicit_base_url!r} != {critic_base_url!r}"
        )
    judge_base_url = (
        critic_base_url
        if critic_model
        else explicit_base_url or adca_base_url
    )
    return {
        "judge_model": judge_model,
        "judge_model_slug": _slugify(judge_model, default="unconfigured-judge"),
        "judge_model_source": source,
        "judge_base_url": judge_base_url,
        "critic_judge_model": critic_model,
        "adca_judge_model": adca_model,
    }


def build_stage_baseline_signature(
    *,
    config: Optional[Mapping[str, Any]],
    resilience_cfg: Mapping[str, Any],
    clean_specs: Sequence[PerturbationSpec],
) -> Dict[str, Any]:
    if isinstance(config, DictConfig):
        resolved = OmegaConf.to_container(config, resolve=True)
        cfg_dict = dict(resolved) if isinstance(resolved, Mapping) else {}
    else:
        cfg_dict = dict(config or {})
    dataset_path = str(
        _select_nested(cfg_dict, ("habitat", "dataset", "data_path"), "")
    )
    dataset_content_hash = ""
    dataset_file = Path(dataset_path)
    if dataset_path and not dataset_file.is_absolute() and not dataset_file.is_file():
        dataset_file = habitat_llm_root().parent / dataset_file
    if dataset_path and dataset_file.is_file():
        digest = hashlib.sha256()
        with open(dataset_file, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        dataset_content_hash = digest.hexdigest()
    elif dataset_path:
        dataset_content_hash = "unresolved:" + dataset_path.replace("\\", "/")
    episode_ids = (
        _normalize_sequence(cfg_dict.get("episode_ids"))
        or _normalize_sequence(cfg_dict.get("evolve_episode_ids"))
        or _normalize_sequence(resilience_cfg.get("anchors"))
    )
    stage_baseline_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    seed_lifecycle = resolve_stage_baseline_seed_lifecycle(resilience_cfg)
    formal_cfg = _stage_baseline_support_config(stage_baseline_cfg)
    judge_identity = _resolve_judge_identity(cfg_dict, stage_baseline_cfg)
    policy_identity = _resolve_evaluated_policy_identity(
        cfg_dict,
        resilience_cfg,
        stage_baseline_cfg,
    )
    critic_cfg = _select_nested(cfg_dict, ("evaluation", "critic"), {}) or {}
    state_encoder_checkpoint = str(
        critic_cfg.get("state_encoder_checkpoint") or ""
    )
    value_checkpoint = str(critic_cfg.get("value_checkpoint") or "")
    state_encoder_id = str(critic_cfg.get("state_encoder_id") or "") or (
        checkpoint_component_id(state_encoder_checkpoint, "state_encoder")
        if state_encoder_checkpoint
        else ""
    )
    value_checkpoint_id = str(critic_cfg.get("value_checkpoint_id") or "") or (
        checkpoint_component_id(value_checkpoint, "value_network")
        if value_checkpoint
        else ""
    )
    reward_shaper_payload = {
        key: critic_cfg.get(key)
        for key in (
            "use_llm_shaping",
            "llm_model",
            "llm_base_url",
            "shaping_weight",
            "reward_shaper_json_mode",
            "call_on_planning_steps",
            "llm_call_frequency",
        )
    }
    reward_shaper_payload.update(
        {
            "schema_version": REWARD_SHAPER_SCHEMA_VERSION,
            "score_weights": REWARD_SHAPER_SCORE_WEIGHTS,
            "planning_step_window": critic_cfg.get("planning_step_window", {}),
            "evaluate_on_rebound": critic_cfg.get("evaluate_on_rebound"),
        }
    )
    payload = {
        "dataset_path": dataset_path,
        "dataset_content_hash": dataset_content_hash,
        "episode_ids": episode_ids,
        "clean_specs": [spec.tag() for spec in clean_specs],
        "seeds": list(seed_lifecycle["calibration_seeds"]),
        "calibration_seeds": list(seed_lifecycle["calibration_seeds"]),
        "evaluation_seeds": list(seed_lifecycle["evaluation_seeds"]),
        "seed_lifecycle_enabled": bool(seed_lifecycle["enabled"]),
        "allow_paired_seeds": bool(seed_lifecycle["allow_paired_seeds"]),
        "intensities": [float(val) for val in resilience_cfg.get("intensities", [])],
        "baseline_json": str(
            resilience_cfg.get("baseline_json", "stage_baseline.json")
        ),
        "output_subdir": str(resilience_cfg.get("output_subdir", "resilience")),
        **judge_identity,
        **policy_identity,
        "stage_baseline_schema_version": STAGE_BASELINE_SCHEMA_VERSION,
        "recovery_feature_version": RECOVERY_FEATURE_VERSION,
        "rebound_formula_version": REBOUND_FORMULA_VERSION,
        "stage_resolver_version": STAGE_RESOLVER_VERSION,
        "stage_baseline_estimator_version": STAGE_BASELINE_ESTIMATOR_VERSION,
        "formal_min_trajectories": int(
            formal_cfg.get(
                "min_independent_trajectories",
                DEFAULT_FORMAL_MIN_TRAJECTORIES,
            )
        ),
        "formal_min_transitions": int(
            formal_cfg.get("min_transitions", DEFAULT_FORMAL_MIN_TRANSITIONS)
        ),
        "require_successful_clean": bool(
            formal_cfg.get("require_successful_clean", False)
        ),
        "allow_family_covariance_shrinkage": bool(
            formal_cfg.get("allow_family_covariance_shrinkage", False)
        ),
        "state_encoder_id": state_encoder_id,
        "value_checkpoint_id": value_checkpoint_id,
        "alignment_scope": str(stage_baseline_cfg.get("alignment_scope", STAGE_BASELINE_ALIGNMENT_SCOPE)),
        "reward_shaper_signature": _identity_digest(reward_shaper_payload),
        "reward_shaper_valid": bool(
            critic_cfg.get(
                "reward_shaper_valid",
                not bool(critic_cfg.get("use_llm_shaping", False)),
            )
        ),
        "critic_lifecycle_valid": bool(
            critic_cfg.get("critic_lifecycle_valid", False)
        ),
    }
    # Per-episode aggregates may be composed across episode shards and clean
    # sampling runs, but must never cross dataset, Judge, policy/planner, or
    # estimator identities. Keep that merge identity separate from the run
    # signature, which also records episode and sampling axes.
    episode_signature_payload = {
        key: payload.get(key)
        for key in (
            "dataset_content_hash",
            "judge_model",
            "judge_base_url",
            "planner_identity",
            "planner_config_signature",
            "evaluated_policy_identity",
            "evaluated_policy_signature",
            "config_identity",
            "config_identity_source",
            "baseline_config_signature",
            "stage_baseline_schema_version",
            "recovery_feature_version",
            "rebound_formula_version",
            "stage_resolver_version",
            "stage_baseline_estimator_version",
            "formal_min_trajectories",
            "formal_min_transitions",
            "require_successful_clean",
            "allow_family_covariance_shrinkage",
            "alignment_scope",
            "state_encoder_id",
            "reward_shaper_signature",
        )
    }
    if payload["alignment_scope"] == "frozen_critic":
        episode_signature_payload["value_checkpoint_id"] = value_checkpoint_id
    payload["baseline_contract_id"] = _identity_digest(
        episode_signature_payload, length=24
    )
    payload["episode_baseline_signature"] = payload["baseline_contract_id"]
    digest = _identity_digest(payload)
    dataset_slug = _slugify(Path(dataset_path).stem or "dataset", default="dataset")
    if episode_ids:
        head = "_".join(_slugify(ep, default="ep") for ep in episode_ids[:6])
        suffix = "-etc" if len(episode_ids) > 6 else ""
        episode_slug = f"eps-{head}{suffix}"
    else:
        episode_slug = "eps-all"
    seed_values = [str(seed) for seed in payload.get("calibration_seeds", [])]
    seed_slug = _slugify("_".join(seed_values) or "seed-default", default="seed-default")
    payload["signature"] = digest
    payload["archive_filename"] = (
        f"stage_baseline__{dataset_slug}__{episode_slug}__s-{seed_slug}__{digest}.json"
    )
    return payload

