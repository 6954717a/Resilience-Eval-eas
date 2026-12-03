"""One episode lifecycle for context evolution and CLARE epoch experiments."""

from __future__ import annotations

from habitat_llm.evaluation.runtime.partnr import PartnrRuntime
from habitat_llm.evaluation.contracts.runtime import EpochPolicy, EpisodeRunner

import json
from pathlib import Path
import traceback

from habitat_llm.evaluation.experiments.execution.session import (
    clear_memory,
    create_environment,
    create_runner,
    prepare_config,
    record_episode,
    save_exception_message,
    select_episode_subset,
    write_to_csv,
)


class ContextEpoch:
    """Context evolution evaluates an epoch before publishing its next version."""

    def instruction_options(self, epoch_id):
        return {}

    def finish_epoch(self, runner, episode_ids):
        pass

    def finish_run(self, runner):
        pass


class ClareEpoch(ContextEpoch):
    def instruction_options(self, epoch_id):
        return {"log_subdirectory": f"batch_{epoch_id}"}

    @staticmethod
    def planners(runner):
        planners = runner.planner
        return planners.values() if isinstance(planners, dict) else (planners,)

    def finish_epoch(self, runner, episode_ids):
        from habitat_llm.planner.clare import clare_evolve_batch

        for planner in self.planners(runner):
            if getattr(planner, "clare_enabled", False):
                clare_evolve_batch(planner, episode_ids)

    def finish_run(self, runner):
        from habitat_llm.planner.clare import get_clare_metrics

        for planner in self.planners(runner):
            if getattr(planner, "clare_enabled", False):
                print("CLARE final metrics:", get_clare_metrics(planner))


def run_evolve(config):
    return run(config, ContextEpoch())


def run_clare(config):
    return run(config, ClareEpoch())


def run(config, mode: EpochPolicy):
    from habitat_llm.agent.env.dataset import CollaborationDatasetV0

    if int(config.get("num_proc", 1)) != 1:
        raise ValueError("Continual evaluation requires num_proc=1 to preserve learning order.")
    config = prepare_config(config)
    dataset = select_episode_subset(
        CollaborationDatasetV0(config.habitat.dataset), config, required=True
    )
    environment = create_environment(config, dataset)
    try:
        runner = create_runner(config, environment)
        if config.mode == "cli":
            return runner.run_instruction(config.instruction or "Go to the bed")
        return run_epochs(config, environment, runner, mode)
    finally:
        PartnrRuntime(environment).close()
        clear_memory()


def run_epochs(config, environment, runner: EpisodeRunner, mode: EpochPolicy):
    from habitat_llm.agent.env.evaluation.evaluation_functions import aggregate_measures
    from habitat_llm.planner.evolve import (
        EvolutionContextManager, apply_evolution_context,
        build_episode_summary, resolve_analysis_roots,
    )

    epoch_cfg = config.get("evolve_demo", {})
    num_epochs = int(epoch_cfg.get("epochs", config.get("evolve_epochs", config.get("num_runs_per_episode", 1))))
    if num_epochs < 1:
        raise ValueError("evolve_demo.epochs must be >= 1")
    context_cfg = config.evaluation.get("context_evolve", {})
    num_episodes = len(PartnrRuntime(environment).episodes)
    output_root = Path(runner.output_dir)
    analysis_roots = resolve_analysis_roots(config, output_root)
    manager = EvolutionContextManager(
        output_root=output_root,
        enabled=bool(context_cfg.get("enabled", False)),
        batch_size=int(context_cfg.get("batch_size", num_episodes)),
        max_history=int(context_cfg.get("max_history", 3)),
        max_context_chars=int(context_cfg.get("max_context_chars", 2000)),
    )
    if epoch_cfg.get("reset_context", False) and manager.enabled:
        manager.episode_history = {}
        manager.context_by_episode = {}
        manager.general_context = None
        manager.batch_counter = 0
        manager.memory_path.unlink(missing_ok=True)

    run_metrics = {}
    for epoch_id in range(num_epochs):
        evaluated_step = int(manager.batch_counter)
        episode_stats = {}
        episode_ids = []
        for _ in range(num_episodes):
            episode = PartnrRuntime(environment).current_episode
            episode_id = str(episode.episode_id)
            episode_ids.append(episode_id)
            output_name = f"episode_{episode_id}_{epoch_id}"
            if manager.enabled:
                apply_evolution_context(runner, manager.get_context(episode_id), episode_id, epoch_id)
            info = {}
            error = None
            try:
                runner.current_run_id = epoch_id
                info = runner.run_instruction(output_name=output_name, **mode.instruction_options(epoch_id))
                episode_stats[episode_id] = record_episode(
                    config, environment, runner, info, run_id=epoch_id,
                    episode_id=episode.episode_id, instruction=episode.instruction,
                    metadata={"evolve_step": evaluated_step, "ge_evolve_step_e": evaluated_step},
                )
            except Exception as exc:
                traceback.print_exc()
                error = str(exc)
                if config.evaluation.log_data:
                    save_exception_message(config, environment)
                if bool(config.get("fail_on_episode_error", False)):
                    raise RuntimeError(f"Episode {episode_id} failed: {exc}") from exc
            if manager.enabled:
                summary = build_episode_summary(
                    analysis_roots=analysis_roots, episode_id=episode_id,
                    episode_filename=output_name, instruction=episode.instruction,
                    info=info, run_id=epoch_id,
                )
                if error:
                    summary["error"] = error
                manager.record_episode_summary(summary)
            PartnrRuntime(environment).reset()
            runner.reset()
            clear_memory()

        finish_epoch(mode, runner, manager, episode_ids)
        if not episode_stats:
            raise RuntimeError(f"Epoch {epoch_id} produced no completed episode metrics.")
        metrics = aggregate_measures(episode_stats)
        run_metrics[str(epoch_id)] = metrics
        runner.print_primary_display_metrics(f"Metrics For Epoch {epoch_id}:", metrics)
        write_to_csv(config.paths.run_result_file_path, metrics)
        version = {
            "epoch_id": epoch_id, "evolve_step_e": evaluated_step,
            "evaluated_evolve_step": evaluated_step, "next_evolve_step": int(manager.batch_counter),
            "context_enabled": bool(manager.enabled),
            "batch_size": int(context_cfg.get("batch_size", 0) or 0),
            "max_history": int(context_cfg.get("max_history", 0) or 0),
            "episode_count": len(episode_stats), "episode_ids": episode_ids,
            "run_metrics": {str(key): float(value) for key, value in metrics.items()},
        }
        path = Path(config.paths.results_dir) / "version_history.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(version) + "\n")
        if epoch_cfg.get("print_context", True) and manager.general_context:
            print("Updated batch guidance:", manager.general_context)
    mode.finish_run(runner)
    metrics = aggregate_measures(run_metrics)
    runner.print_primary_display_metrics("Metrics Across All Epochs:", metrics)
    write_to_csv(config.paths.end_result_file_path, metrics)
    return metrics


def finish_epoch(mode, runner, manager, episode_ids):
    """Each enabled learning system receives the same completed epoch identity."""
    unique_ids = list(dict.fromkeys(episode_ids))
    if unique_ids:
        mode.finish_epoch(runner, unique_ids)
        if manager.enabled:
            manager.evolve_batch(unique_ids)
