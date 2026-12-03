"""Method diagnostics collected after episode completion."""


from typing import Any, Dict, List


def collect_cyclevla_metrics(planner: Any, total_planning_steps: int) -> Dict[str, Any]:
    """Export CycleVLA episode metrics."""
    metrics = {
        "vlm_predictions": 0, "vlm_backtracks": 0, "vlm_backtrack_rate": 0.0,
        "mbr_sample_count": 0, "mbr_consensus_dist": 0.0,
        "subtask_completion_rate": 0.0, "subtask_total": 0,
        "subtask_completed": 0, "subtask_failed": 0,
        "cognitive_backtrack_events": [],
    }
    if not getattr(planner, "use_cycle_vla", False):
        return metrics
    from habitat_llm.planner.cyclevla import get_cycle_statistics
    observed = get_cycle_statistics(planner)
    metrics.update(observed)
    metrics["semantic_verification_count"] = observed.get("vlm_predictions", 0)
    metrics["prediction_source"] = observed["cyclevla_observation_mode"]
    metrics["total_planning_steps"] = total_planning_steps
    events = observed.get("cyclevla_events", [])
    metrics["cognitive_backtrack_events"] = [event for event in events if event.get("event") == "rollback"]
    metrics["verification_events"] = [event for event in events if event.get("event") == "subtask_verification"]
    metrics["retry_events"] = [event for event in events if event.get("event") == "mbr_retry_generated"]
    metrics["termination_reason"] = getattr(planner, "termination_reason", None)
    manager = getattr(planner, "_cycle_subtask_mgr", None)
    if manager is not None:
        metrics["subtask_details"] = [subtask.to_dict() for subtask in manager.subtasks]
        metrics["subtask_total"] = len(manager.subtasks)
        metrics["subtask_completed"] = sum(subtask.status == "completed" for subtask in manager.subtasks)
        metrics["subtask_failed"] = sum(subtask.status == "failed" for subtask in manager.subtasks)
        if manager.subtasks:
            metrics["subtask_completion_rate"] = metrics["subtask_completed"] / len(manager.subtasks)
    return metrics


def collect_inner_monologue_metrics(
    planner: Any,
    planner_infos: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Export completed-action feedback counters and rate denominators."""
    if not getattr(planner, "inner_monologue_enabled", False):
        return {"inner_monologue_enabled": False}
    stats = planner.feedback_generator.get_statistics()
    success = stats["success_count"]
    failure = stats["failure_count"]
    known_outcomes = success + failure
    replans = int(planner.replanning_count)
    corrections = stats["correction_attempts"]
    return {
        "inner_monologue_enabled": True,
        "method": "inner_monologue",
        "feedback_generation_count": stats["feedback_count"],
        "feedback_success_count": success,
        "feedback_failure_count": failure,
        "observed_outcome_count": known_outcomes,
        "feedback_success_rate": success / known_outcomes if known_outcomes else None,
        "feedback_success_rate_valid": known_outcomes > 0,
        "thought_generation_count": stats["thought_generation_count"],
        "replan_steps": replans,
        "thought_generation_rate": stats["thought_generation_count"] / replans if replans else None,
        "thought_generation_rate_valid": replans > 0,
        "correction_attempts": corrections,
        "correction_successes": stats["correction_successes"],
        "correction_effectiveness": stats["correction_successes"] / corrections if corrections else None,
        "correction_effectiveness_valid": corrections > 0,
        "feedback_sources_used": dict(stats["feedback_source_counts"]),
    }


def collect_saycan_metrics(
    planner: Any,
    planner_infos: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Export SayCan episode metrics."""
    if not getattr(planner, "saycan_enabled", False):
        return {"saycan_enabled": False}
    analysis = planner.saycan_analyzer.analyze_episode()
    steps = planner.saycan_analyzer.step_data
    metrics = {
        "saycan_enabled": True,
        "method": "saycan",
        "language_score_source": sorted({
            candidate.language_score_source for step in steps for candidate in step.candidates
        }),
        "affordance_score_source": "saycan",
        "scoring_rule": "conditional_token_log_likelihood_plus_log_affordance",
        "decision_count": len(steps),
        "decision_metrics_valid": bool(steps),
        "score_population": "selected_action_with_fallback_zero",
    }
    if not steps:
        return metrics
    summary = analysis["summary"]
    violations = summary["stability_violations"]
    violation_rate = summary["stability_violation_rate"]
    metrics.update({
        "mean_say_score": summary["mean_say_score"],
        "mean_can_score": summary["mean_can_score"],
        "mean_total_score": summary["mean_total_score"],
        "stability_violations": violations,
        "stability_violation_rate": violation_rate,
        "saycan_stability_score": 1.0 - violation_rate,
        "saycan_filter_effectiveness": violation_rate,
        "filter_effectiveness_definition": "fallback_fraction",
        "affordance_by_skill": analysis["affordance_analysis"]["by_skill"],
        "score_variance": float(summary["std_total_score"]) ** 2,
    })
    monitor = planner.saycan_policy.stability_monitor
    metrics["recent_variance"] = monitor.compute_score_variance(window=10)
    metrics["recent_variance_valid"] = len(monitor.score_history) >= 2
    metrics["recent_variance_population"] = "best_candidate_last_ten_tracked_scores"
    return metrics


def collect_clare_metrics(
    planner: Any,
    total_planning_steps: int
) -> Dict[str, Any]:
    """Export CLARE episode metrics."""
    if not getattr(planner, "clare_enabled", False):
        return {"clare_enabled": False}
    from habitat_llm.planner.clare.planner_integration import get_clare_metrics

    return {
        "clare_enabled": True,
        **get_clare_metrics(planner),
        "adapter_list": list(planner.clare_components["adapter_manager"].adapters),
    }


def collect_copal_metrics(planner, total_planning_steps):
    """Report recovery attempts separately from failed skill executions."""
    if not getattr(planner, "use_copal", False):
        return {}
    values = planner.copal_recovery_metrics.get_metrics()
    builder = planner.copal_context_builder
    failures = builder.get_statistics()["failure_count"]
    values.update(
        copal_mttr=values["copal_rstc"],
        copal_mttr_valid=values["copal_successful_recoveries"] > 0,
        copal_failure_count=failures,
        copal_mtbf=total_planning_steps / failures if failures else 0.0,
        copal_mtbf_valid=failures > 0,
        copal_action_history=[{
            "step_id": step.step_id, "action": step.action,
            "success": step.success, "observation": step.observation,
        } for step in builder.history_manager._history],
    )
    return values


def collect_method_metrics(planner, planner_infos):
    """Keep independent planner/method results separate for downstream comparison."""
    planners = planner if isinstance(planner, dict) else {"centralized": planner}
    results = {}
    for planner_id, current in planners.items():
        steps = int(getattr(current, "replanning_count", 0))
        collectors = (
            ("copal", bool(getattr(current, "use_copal", False)), collect_copal_metrics, steps),
            ("cyclevla", bool(getattr(current, "use_cycle_vla", False)), collect_cyclevla_metrics, steps),
            ("inner_monologue", bool(getattr(current, "inner_monologue_enabled", False)), collect_inner_monologue_metrics, planner_infos),
            ("saycan", bool(getattr(current, "saycan_enabled", False)), collect_saycan_metrics, planner_infos),
            ("clare", bool(getattr(current, "clare_enabled", False)), collect_clare_metrics, steps),
        )
        values = {name: collect(current, argument) for name, enabled, collect, argument in collectors if enabled}
        smart_plan = getattr(current, "smart_llm_plan", None)
        if smart_plan is not None:
            values["smart_llm"] = {"method": "smart_llm", "plan": smart_plan}
        if values:
            results[str(planner_id)] = values
    return results

