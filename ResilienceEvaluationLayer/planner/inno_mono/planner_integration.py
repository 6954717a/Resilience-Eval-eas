"""Inner Monologue lifecycle and persistent prompt feedback."""

from typing import Any, Dict, Optional


def initialize_inner_monologue(planner) -> None:
    from habitat_llm.planner.inno_mono.feedback_generator import FeedbackGenerator

    planner.feedback_generator = FeedbackGenerator(
        config=planner.planner_config.get("inner_monologue", {}),
        env_interface=planner.env_interface,
    )


def reset_inner_monologue(planner) -> None:
    planner.feedback_generator.reset_statistics()
    planner._last_feedback_was_failure = False
    planner._inner_feedback_completions = {}


def record_inner_monologue_thought(planner, response: str) -> None:
    if "Thought:" in response:
        planner.feedback_generator.record_thought_generation()


def process_inner_monologue_execution(planner, responses, is_replanning_step):
    """Consume completed skill feedback before the next planning decision."""
    consumed = getattr(planner, "_inner_feedback_completions", {})
    completed = {}
    for agent_id, response in responses.items():
        if not response or "in progress" in response.lower():
            continue
        identity = (planner.replanning_count, tuple(planner.last_high_level_actions.get(agent_id, ())))
        if consumed.get(agent_id) != identity:
            completed[agent_id] = response
            consumed[agent_id] = identity
    planner._inner_feedback_completions = consumed
    if completed:
        world_state = planner.perception_connector.extract_world_state(planner.env_interface)
        generate_and_inject_feedback(planner, completed, world_state or {})


def generate_and_inject_feedback(
    planner,
    responses: Dict[int, str],
    world_state: Dict[str, Any],
    critic_feedback: Optional[Dict[str, Any]] = None,
    rebound_feedback: Optional[Dict[str, Any]] = None,
) -> None:
    """Generate feedback, retain it in prompt history, and track corrections."""
    generator = planner.feedback_generator
    if generator is None:
        return
    feedback = generator.generate_feedback(
        agent_responses=responses,
        last_actions=planner.last_high_level_actions,
        world_state=world_state,
        critic_feedback=critic_feedback,
        rebound_feedback=rebound_feedback,
    )
    if not feedback:
        return
    planner.add_method_feedback("Feedback", generator.format_feedback_as_text(feedback))
    has_failure = any(
        info.get("success") is False
        for info in feedback.get("success_detection", {}).values()
    )
    if has_failure:
        generator.record_correction_attempt(success=False)
    elif planner._last_feedback_was_failure and any(
        info.get("success") is True
        for info in feedback.get("success_detection", {}).values()
    ):
        generator.record_correction_attempt(success=True)
    if any(info.get("success") is not None for info in feedback.get("success_detection", {}).values()):
        planner._last_feedback_was_failure = has_failure


def collect_inner_monologue_info(planner, planner_info):
    planner_info["inner_monologue"] = {
        "method": "inner_monologue",
        "feedback_timing": "skill_completion_before_next_replan",
    }
