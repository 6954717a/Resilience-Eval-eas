"""CoPAL corrective feedback integration."""
from typing import Any, Dict

def initialize_copal(planner: Any) -> None:
    from habitat_llm.planner.copal.corrective_context import CoPALContextBuilder
    from habitat_llm.evaluation.analysis.methods.copal.recovery_metrics import (RecoveryMetrics)

    config = planner.copal_config
    planner.copal_context_builder = CoPALContextBuilder(
        max_context_chars=config.get("max_context_chars", 300),
        include_history=config.get("include_history_in_context", True),
        history_steps=config.get("context_history_steps", 3),
        config=config,
    )
    planner.error_translator = planner.copal_context_builder.error_translator
    planner.copal_recovery_metrics = RecoveryMetrics(config)
    planner._copal_feedback_seen = {}
    planner._copal_failed_agents = set()


def reset_copal(planner: Any) -> None:
    planner.copal_context_builder.reset()
    planner.copal_recovery_metrics.reset()
    planner._copal_feedback_seen = {}
    planner._copal_failed_agents = set()


def record_copal_tokens(planner: Any, prompt: str, response: str) -> None:
    metrics = planner.copal_recovery_metrics
    metrics.record_tokens(
        tokens=(len(prompt) + len(response)) // 4,
        is_recovery=metrics.is_in_recovery(),
    )
    planner._copal_feedback_seen.clear()


def process_copal_feedback(planner: Any, responses: Dict[int, str]) -> None:
    """Record completed actions and persist every agent's corrective feedback."""
    builder = planner.copal_context_builder
    metrics = planner.copal_recovery_metrics
    batch_in_recovery = metrics.is_in_recovery()
    for agent_id, response in responses.items():
        if not response or "still in progress" in response.lower():
            continue
        action = planner.last_high_level_actions.get(agent_id)
        if not action or action[0] == "Wait":
            continue
        signature = (planner.replanning_count, tuple(action), response)
        if planner._copal_feedback_seen.get(agent_id) == signature:
            continue
        planner._copal_feedback_seen[agent_id] = signature
        action_text = f"{action[0]}[{action[1]}]" if action[1] else action[0]
        failed = builder.error_translator.is_failure({}, response)
        builder.record_step(action_text, response, success=not failed, info={"agent_uid": agent_id})
        metrics.record_step(is_recovery_step=batch_in_recovery)
        if failed:
            planner._copal_failed_agents.add(agent_id)
            if not metrics.is_in_recovery():
                metrics.start_recovery(
                    step=planner.replanning_count, action_type=action[0], error_type="execution"
                )
            context = builder.build(
                failed_action=action_text, error_response=response,
                info={"skill_success": False, "agent_uid": agent_id},
                compact=planner.copal_config.get("use_compact_format", False),
            )
            planner.add_method_feedback(f"CoPAL agent {agent_id}", context)
        else:
            planner._copal_failed_agents.discard(agent_id)
    if metrics.is_in_recovery() and not planner._copal_failed_agents:
        metrics.end_recovery(step=planner.replanning_count, success=True)


def finalize_copal(planner: Any, instruction: str, info: Dict[str, Any], action_history: Any) -> None:
    """Close unresolved recovery before final episode metrics are collected."""
    if planner.copal_recovery_metrics.is_in_recovery():
        planner.copal_recovery_metrics.end_recovery(planner.replanning_count, success=False)


def collect_copal_info(planner: Any, planner_info: Dict[str, Any]) -> None:
    planner_info["copal"] = {
        "method": "copal",
        **planner.copal_context_builder.get_statistics(),
        **planner.copal_recovery_metrics.get_metrics(),
    }
