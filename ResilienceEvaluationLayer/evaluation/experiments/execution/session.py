"""Shared configuration, episode selection, environment and result lifecycle."""

from __future__ import annotations

from habitat_llm.evaluation.runtime.partnr import PartnrRuntime

import gc
import json
from pathlib import Path
import traceback


def clear_memory():
    """Release cyclic Python objects between Habitat episodes."""
    gc.collect()


def select_episodes(episodes, *, indices=None, ids=None, required=False):
    """Validate one selector and preserve dataset order for id selection."""
    if indices is not None and ids is not None:
        raise ValueError("Choose one episode selector: indices or ids.")
    if indices is not None:
        indices = list(indices)
        if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
            raise ValueError("Episode indices must be integers.")
        if len(set(indices)) != len(indices):
            raise ValueError("Episode indices must be unique.")
        if any(index < 0 or index >= len(episodes) for index in indices):
            raise ValueError("Episode index out of range.")
        selected = [episodes[index] for index in indices]
    elif ids is not None:
        ids = [str(value) for value in ids]
        if len(set(ids)) != len(ids):
            raise ValueError("Episode ids must be unique.")
        wanted = set(ids)
        selected = [episode for episode in episodes if str(episode.episode_id) in wanted]
        missing = sorted(wanted - {str(episode.episode_id) for episode in selected})
        if missing:
            raise ValueError(f"Could not find episode ids: {missing}")
    else:
        if required:
            raise ValueError("Provide episode_indices or episode_ids for continual evaluation.")
        selected = list(episodes)
    if not selected:
        raise ValueError("Episode selection must contain at least one episode.")
    return selected


def select_episode_subset(dataset, config, *, required=False):
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0

    indices = config.get("episode_indices")
    ids = config.get("episode_ids")
    legacy_indices = config.get("evolve_episode_indices")
    legacy_ids = config.get("evolve_episode_ids")
    if indices is not None and legacy_indices is not None:
        raise ValueError("Use episode_indices as the single index selector.")
    if ids is not None and legacy_ids is not None:
        raise ValueError("Use episode_ids as the single id selector.")
    selected = select_episodes(
        dataset.episodes,
        indices=indices if indices is not None else legacy_indices,
        ids=ids if ids is not None else legacy_ids,
        required=required,
    )
    return CollaborationDatasetV0(config=config.habitat.dataset, episodes=selected)


def get_output_file(config, env_interface):
    dataset_name = Path(config.habitat.dataset.data_path).name
    episode_id = PartnrRuntime(env_interface).current_episode.episode_id
    path = Path(config.paths.results_dir) / dataset_name / "stats" / f"{episode_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_exception_message(config, env_interface):
    get_output_file(config, env_interface).write_text(
        json.dumps({"success": False, "info": traceback.format_exc()}), encoding="utf-8"
    )


def save_success_message(config, env_interface, info):
    get_output_file(config, env_interface).write_text(
        json.dumps({"success": True, "stats": json.dumps(info)}), encoding="utf-8"
    )


def write_to_csv(file_name, result_dict):
    from habitat_llm.evaluation.exports.tables import (
        append_csv_rows,
    )

    row = dict(sorted(result_dict.items()))
    append_csv_rows(file_name, [row], fieldnames=list(row), schema_policy="expand", empty_policy="error")


def write_config(config):
    from habitat_llm.config_redaction import redacted_config_yaml, write_redacted_config_copy

    output_dir = Path(config.paths.results_dir) / Path(config.habitat.dataset.data_path).name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(redacted_config_yaml(config), encoding="utf-8")
    if "planner" in config.evaluation:
        planners = [("", config.evaluation.planner)]
    else:
        planners = [(f"_{name}", agent.planner) for name, agent in config.evaluation.agents.items()]
    for suffix, planner in planners:
        plan_config = planner.get("plan_config")
        if plan_config is None:
            continue
        llm_config = plan_config.get("llm") or {}
        server_dir = llm_config.get("serverdir")
        if server_dir:
            source = Path(server_dir) / "config.yaml"
            if source.is_file():
                write_redacted_config_copy(source, output_dir / f"config_rlm{suffix}.yaml")


def prepare_config(config):
    from habitat_llm.utils import fix_config, setup_config

    fix_config(config)
    config = setup_config(config, int(config.get("seed", 47668090)))
    write_config(config)
    return config


def create_environment(config, dataset):
    from habitat_llm.agent.env import (
        EnvironmentInterface, register_actions, register_measures,
        register_sensors, remove_visual_sensors,
    )

    if config.env != "habitat":
        raise ValueError(f"Evaluation requires the habitat environment, received {config.env!r}.")
    if not config.evaluation.save_video and not config.evaluation.get("use_rgb", False):
        remove_visual_sensors(config)
    register_sensors(config)
    register_actions(config)
    register_measures(config)
    environment = EnvironmentInterface(config, dataset=dataset, init_wg=False)
    try:
        environment.initialize_perception_and_world_graph()
    except Exception:
        PartnrRuntime(environment).close()
        raise
    return environment


def create_runner(config, environment):
    from habitat_llm.evaluation import CentralizedEvaluationRunner, DecentralizedEvaluationRunner

    factories = {"centralized": CentralizedEvaluationRunner, "decentralized": DecentralizedEvaluationRunner}
    runner_type = config.evaluation.type
    if runner_type not in factories:
        raise ValueError(f"Unknown evaluation.type {runner_type!r}; choose one of {sorted(factories)}.")
    runner = factories[runner_type](config.evaluation, environment)
    install_runtime_perturbation(config, runner)
    return runner


def install_runtime_perturbation(config, runner):
    """Install the requested treatment; configuration failures propagate to the run."""
    from omegaconf import OmegaConf

    raw = OmegaConf.select(config, "evaluation.runtime_perturbation")
    if raw is None:
        return
    from habitat_llm.evaluation.perturbation import PerturbationInjector, PerturbationSpec

    values = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(values, dict):
        raise ValueError("evaluation.runtime_perturbation must be a mapping.")
    spec = PerturbationSpec(
        kind=str(values.get("kind", "clean")), seed=int(values.get("seed", 0)),
        intensity=float(values.get("intensity", 1.0)), extras=dict(values.get("extras") or {}),
    )
    runner.perturbation_injector = PerturbationInjector(spec=spec)


def record_episode(config, environment, runner, info, *, run_id, episode_id, instruction, metadata=None):
    from habitat_baselines.utils.info_dict import extract_scalars_from_info
    from habitat_llm.evaluation.reporting import (
        build_episode_csv_metrics,
        collect_episode_stats_keys,
    )

    info["run_id"] = run_id
    keys = collect_episode_stats_keys(info)
    keys.update(key for key in info if key.startswith("resilience_clare_"))
    ignored = (set(info) - keys) | {key for key, value in info.items() if value is None}
    stats = extract_scalars_from_info(info, ignore_keys=ignored)
    runner.print_primary_display_metrics(f"Metrics For Run {run_id} Episode {episode_id}:", stats)
    row = build_episode_csv_metrics(stats, info) | {
        "run_id": run_id, "episode_id": episode_id, "instruction": instruction,
    } | (metadata or {})
    comparison = config.get("comparison", {})
    if comparison:
        row["compared_method"] = comparison["method"]
        row["compared_lifecycle"] = comparison["lifecycle"]
    if config.evaluation.log_data:
        save_success_message(config, environment, stats)
    write_to_csv(config.paths.epi_result_file_path, row)
    return stats
