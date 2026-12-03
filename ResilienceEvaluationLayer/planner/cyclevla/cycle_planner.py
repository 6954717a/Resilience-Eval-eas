"""CycleVLA planner pipeline."""

from habitat_llm.planner.cyclevla.subtask_manager import SubtaskManager
from .vlm_predictor import CycleVLMPredictor
from .mbr_sampler import MBRActionSampler
from .rollback import CognitiveRollbackTool

METHOD_ID = "cyclevla"


def record_cycle_feedback(planner, responses):
    if getattr(planner, "_cycle_initialized", False):
        planner._cycle_subtask_mgr.record_execution(planner.last_high_level_actions, responses)


def _save_current_checkpoint(planner, world_state):
    manager = planner._cycle_subtask_mgr
    if not planner._cycle_rollback.has_checkpoint(manager.current_idx):
        planner._cycle_rollback.save_checkpoint(manager.current_idx, world_state, manager.step_count)


def _terminal_response(planner, reason, message):
    planner.termination_reason = reason
    marker = planner.end_expression
    if isinstance(marker, list):
        marker = marker[0]
    return f"Thought: {message}\n{marker}"


def run_cycle_pipeline(planner, instruction, env_interface, llm_config):
    config = planner.planner_config.get("cyclevla", {})
    world_state = planner.perception_connector.extract_world_state(env_interface)
    if not world_state:
        raise ValueError("CycleVLA semantic verification requires an observed world state")
    if not getattr(planner, "_cycle_initialized", False):
        _initialize_cycle_components(planner, config, env_interface, instruction, world_state)
    manager = planner._cycle_subtask_mgr
    subtask = manager.get_current_subtask()
    if subtask is None:
        return _terminal_response(planner, "planner_done", "All decomposed postconditions were verified.")
    _save_current_checkpoint(planner, world_state)
    manager.advance_step()
    progress = manager.estimate_progress(subtask, [], world_state)
    boundary_reason = manager.boundary_reason(subtask)
    if boundary_reason:
        verifier = planner._cycle_vlm
        decision, target = verifier.predict_and_plan(
            observations={}, current_subtask=subtask, subtask_list=manager.subtasks,
            progress=progress, world_state=world_state,
            action_history=list(manager.execution_events),
        )
        planner.cyclevla_events.append({
            "event": "subtask_verification", "subtask": subtask.idx,
            "boundary_reason": boundary_reason, "assessment": dict(verifier.last_assessment),
        })
        if decision == "backtrack":
            source = subtask.idx
            if not planner._cycle_rollback.has_checkpoint(target):
                raise RuntimeError(f"CycleVLA recovery checkpoint {target} is unavailable")
            if not manager.rollback_to(target):
                manager.mark_failed(source)
                return _terminal_response(planner, "cyclevla_retry_exhausted", "The subtask recovery budget was exhausted.")
            target_instruction = manager.get_current_subtask().instruction
            planner._cycle_rollback.rollback_to(
                target, from_subtask_idx=source,
                reason=verifier.last_assessment["evidence"],
                confidence="semantic_verification", subtask_instruction=target_instruction,
            )
            planner._cycle_rollback.clear_checkpoints_after(target)
            response, selected_actions = planner._cycle_mbr.sample_and_select(
                instruction, {}, env_interface.world_graph.get(planner.agents[0].uid),
                current_subtask_instruction=target_instruction,
            )
            planner.cyclevla_events.append({
                "event": "mbr_retry_generated", "target_subtask_idx": target,
                "from_subtask_idx": source, "retry_count": manager.retry_counts[target],
                "selected_actions": selected_actions,
                "selection": dict(planner._cycle_mbr.last_selection),
            })
            return response
        if decision == "complete":
            manager.mark_complete(subtask.idx)
            subtask = manager.get_current_subtask()
            if subtask is None:
                return _terminal_response(planner, "planner_done", "All decomposed postconditions were verified.")
            _save_current_checkpoint(planner, world_state)
        elif manager.step_count - (subtask.start_step or 0) >= manager.max_subtask_steps:
            manager.mark_failed(subtask.idx)
            return _terminal_response(planner, "cyclevla_subtask_budget", "The active subtask exhausted its planning budget.")
        manager.clear_execution_events()
    guidance = (
        f"Active subtask {subtask.idx + 1}/{len(manager.subtasks)}: {subtask.instruction}\n"
        f"Required preconditions: {subtask.preconditions}\n"
        f"Required postconditions: {subtask.postconditions}\n"
        "Execute a productive skill grounded in the current semantic world state."
    )
    planner.enqueue_context_update("CycleVLA Subtask", guidance)
    return planner.generate_action_response()


def _initialize_cycle_components(planner, config, env_interface, instruction, world_state=None):
    # Validate components before making the decomposition request.
    planner._cycle_vlm = CycleVLMPredictor(planner.llm, config)
    planner._cycle_mbr = MBRActionSampler(planner, config)
    planner._cycle_subtask_mgr = SubtaskManager(planner.llm, config)
    planner._cycle_rollback = CognitiveRollbackTool(planner)
    planner._cycle_subtask_mgr.decompose_task(
        instruction, world_state or planner.perception_connector.extract_world_state(env_interface),
        available_tools=planner.tool_list,
    )
    planner.cyclevla_events = []
    planner._cycle_initialized = True


def reset_cycle_state(planner):
    planner._cycle_initialized = False
    for name, reset in (("_cycle_subtask_mgr", "reset"), ("_cycle_rollback", "reset"),
                        ("_cycle_vlm", "reset_statistics"), ("_cycle_mbr", "reset_statistics")):
        component = getattr(planner, name, None)
        if component is not None:
            getattr(component, reset)()
    planner.cyclevla_events = []


def get_cycle_statistics(planner):
    stats = {"cycle_enabled": getattr(planner, "_cycle_initialized", False),
             "method": METHOD_ID,
             "cyclevla_observation_mode": "semantic_state",
             "cyclevla_distance_metric": "structured_action",
             "cyclevla_recovery_mode": "planning_context_with_current_world"}
    manager = getattr(planner, "_cycle_subtask_mgr", None)
    if manager is not None:
        stats.update(subtask_count=len(manager.subtasks), current_subtask_idx=manager.current_idx,
                     step_count=manager.step_count, subtask_summary=manager.get_subtask_summary(),
                     cyclevla_retry_counts=dict(manager.retry_counts))
    rollback = getattr(planner, "_cycle_rollback", None)
    if rollback is not None:
        stats.update(rollback.get_statistics())
    verifier = getattr(planner, "_cycle_vlm", None)
    if verifier is not None:
        data = verifier.get_statistics()
        stats.update(vlm_predictions=data["prediction_count"], vlm_backtracks=data["backtrack_count"],
                     vlm_backtrack_rate=data["backtrack_rate"], cyclevla_verification=data)
    sampler = getattr(planner, "_cycle_mbr", None)
    if sampler is not None:
        data = sampler.get_statistics()
        stats.update(mbr_sample_count=data["sample_count"], mbr_consensus_dist=data["avg_consensus_distance"],
                     cyclevla_mbr_selection=data["mbr_selection"])
    stats["cyclevla_events"] = list(getattr(planner, "cyclevla_events", []))
    return stats
