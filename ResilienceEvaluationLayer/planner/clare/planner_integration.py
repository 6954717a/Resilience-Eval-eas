"""PARTNR integration for CLARE-inspired reconstruction routing and prompt skills."""
from __future__ import annotations

from pathlib import Path


def initialize_clare_method(planner) -> None:
    planner.clare_components = initialize_clare(planner, planner.planner_config.get("clare", {}))
    planner.clare_pending_episodes = []
    reset_clare_episode(planner)


def reset_clare_episode(planner) -> None:
    """Reset episode routing while retaining the batch learning buffer."""
    planner._clare_routed = False
    planner._clare_route_result = None
    planner._clare_observation_text = ""


def observe_clare_task(planner, world_graph) -> None:
    if not planner._clare_routed:
        planner._clare_observation_text = "\n".join(
            f"Agent {agent_id}:\n{world_graph[agent_id].get_world_descr()}"
            for agent_id in sorted(getattr(planner, "agent_indices", ()), key=str)
        )
        context = clare_route_task(planner, planner.current_instruction)
        clare_inject_context(planner, context)
        planner._clare_routed = True


def process_clare_plan(planner, response) -> None:
    planner.clare_components["planning_steps"] += 1


def collect_clare_info(planner, planner_info) -> None:
    planner_info.update(get_clare_metrics(planner))


def initialize_clare(planner, config):
    from habitat_llm.planner.clare.adapter_manager import AdapterManager
    from habitat_llm.planner.clare.router import TaskRouter
    from habitat_llm.evaluation.analysis.methods.clare import (ContinualMetricsTracker)

    manager = AdapterManager(
        Path(config.get("output_dir", "clare_adapters")), int(config.get("max_adapters", 20))
    )
    routing = config.get("router", {})
    evolution = config.get("evolution", {})
    min_samples = int(evolution.get("min_episodes_for_training", 3))
    router = TaskRouter(
        manager, embedding_model=str(routing.get("embedding_model", "all-MiniLM-L6-v2")),
        expansion_threshold=float(routing.get("expansion_threshold", 1.0)),
        latent_dim=int(routing.get("latent_dim", 8)), min_samples=min_samples,
        error_std_floor=float(routing.get("error_std_floor", 1e-4)),
    )
    tracker = ContinualMetricsTracker()
    for task_id in manager.discriminators:
        tracker.record_learning_task(task_id)
    return {
        "adapter_manager": manager, "router": router, "metrics_tracker": tracker,
        "config": config, "planning_steps": 0,
    }


def clare_route_task(planner, instruction):
    if not getattr(planner, "clare_enabled", False):
        return None
    components = planner.clare_components
    result = components["router"].route(
        instruction, observation_text=planner._clare_observation_text,
    )
    planner._clare_route_result = result
    components["metrics_tracker"].record_routing(
        instruction, result.matched_task_id, result.is_ood, result.confidence,
    )
    # Inference follows the smallest reconstruction error even for novel inputs.
    # Novelty controls offline expansion after enough observed episodes arrive.
    if result.matched_task_id is None:
        return None
    return components["adapter_manager"].get_context_for_prompt(result.matched_task_id)


def clare_inject_context(planner, context) -> None:
    if context:
        planner.set_evolution_context("CLARE PARTNR Skill Guidance", context)


def clare_record_episode(planner, instruction, info, action_history) -> None:
    if not getattr(planner, "clare_enabled", False):
        return
    result = getattr(planner, "_clare_route_result", None)
    task_id = result.matched_task_id if result is not None else None
    trajectory = []
    for agent_id in getattr(planner, "agent_indices", ()):
        actions = (action_history or {}).get(agent_id, ())
        for action in actions[-10:]:
            trajectory.append({
                "agent": str(agent_id), "action": str(getattr(action, "action", "")),
                "response": str(getattr(action, "response", "")),
            })
    planner.clare_pending_episodes.append({
        "instruction": instruction, "task_id": task_id,
        "info": {
            "task_percent_complete": info.get("task_percent_complete", 0.0),
            "task_state_success": info.get("task_state_success", False),
        },
        "trajectory": trajectory,
        "observation_text": planner._clare_observation_text,
    })
    if task_id is not None:
        success = bool(info.get("task_state_success", False))
        planner.clare_components["adapter_manager"].record_outcome(task_id, success)
    from habitat_llm.planner.clare.evolution_trainer import (instruction_group_id)
    planner.clare_components["metrics_tracker"].record_task_result(
        instruction_group_id(instruction), bool(info.get("task_state_success", False)),
    )


def clare_evolve_batch(planner, episode_ids):
    if not getattr(planner, "clare_enabled", False) or not planner.clare_pending_episodes:
        return []
    from habitat_llm.planner.clare.evolution_trainer import CLAREEvolutionTrainer

    components = planner.clare_components
    config = components["config"].get("evolution", {})
    trainer = CLAREEvolutionTrainer(
        components["adapter_manager"], components["router"],
        min_episodes_for_training=int(config.get("min_episodes_for_training", 3)),
        max_patterns_per_adapter=int(config.get("max_patterns_per_adapter", 10)),
    )
    for episode in planner.clare_pending_episodes:
        trainer.record_episode(**episode)
    results = trainer.evolve_batch(episode_ids)
    planner.clare_pending_episodes = trainer.pending_episodes
    tracker = components["metrics_tracker"]
    for result in results:
        if result["success"]:
            tracker.record_learning_task(result["task_id"])
            if result["is_new_adapter"]:
                tracker.record_expansion(result["adapter_id"], result["n_episodes_used"])
    return results


def get_clare_metrics(planner):
    if not getattr(planner, "clare_enabled", False):
        return {}
    from habitat_llm.planner.clare.adapter_manager import IMPLEMENTATION

    components = planner.clare_components
    return {
        **components["metrics_tracker"].get_summary(),
        **components["router"].get_routing_stats(),
        "clare_adapter_count": len(components["adapter_manager"].adapters),
        "clare_planning_steps": components["planning_steps"],
        "clare_implementation": IMPLEMENTATION,
    }
