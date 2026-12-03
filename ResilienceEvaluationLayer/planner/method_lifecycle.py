"""Ordered lifecycle for planner methods.

The registry composes independent methods. Generation has one owner, selected
once with CycleVLA > phase planning > the planner's generation implementation.
Callbacks receive the planner followed by the event arguments documented below.
Only ``before_replan`` can return a completed action result to short-circuit a
planning step; all other callbacks update their method state in place.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class PlannerMethod:
    name: str
    callbacks: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    generate: Optional[Callable[..., str]] = None
    generation_priority: int = 0


class PlannerMethodLifecycle:
    """Dispatch configured methods in registry order, with explicit failures.

    Events and arguments after ``planner``:
    initialize/reset/agents_changed: none
    before_step: world_graph
    before_replan: instruction, observations, planner_info, print_str
    after_generation: prompt, response
    after_plan/guard_termination: response
    after_execution: responses, is_replanning_step
    after_feedback: responses
    collect_info: planner_info
    episode_end: instruction, info, action_history
    """

    EVENTS = frozenset({
        "initialize", "reset", "agents_changed", "before_step", "before_replan",
        "after_generation", "after_plan", "guard_termination", "after_execution",
        "after_feedback", "collect_info", "episode_end",
    })

    def __init__(self, planner: Any, methods: Sequence[PlannerMethod]):
        self.planner = planner
        self.methods = tuple(methods)
        names = [method.name for method in self.methods]
        if len(names) != len(set(names)):
            raise ValueError("Planner method names must be unique")
        self._callbacks = {event: [] for event in self.EVENTS}
        for method in self.methods:
            for event, callback in method.callbacks.items():
                if event not in self.EVENTS:
                    raise ValueError(f"Unknown planner lifecycle event: {event}")
                self._callbacks[event].append((method.name, callback))
        generators = [method for method in self.methods if method.generate is not None]
        self.generation_method = max(
            generators, key=lambda method: method.generation_priority, default=None
        )

    def emit(self, event: str, *args: Any) -> Any:
        for name, callback in self._callbacks[event]:
            try:
                result = callback(self.planner, *args)
            except Exception as exc:
                raise RuntimeError(
                    f"Planner method '{name}' failed during {event}: {exc}"
                ) from exc
            if event == "before_replan" and result is not None:
                return result
        return None

    def generate(self, instruction: str) -> str:
        if self.generation_method is None:
            return self.planner.generate_action_response(prompt_override=None)
        method = self.generation_method
        try:
            return method.generate(self.planner, instruction)
        except Exception as exc:
            raise RuntimeError(
                f"Planner method '{method.name}' failed during generation: {exc}"
            ) from exc


def build_method_lifecycle(planner: Any) -> PlannerMethodLifecycle:
    """Resolve configuration once; preserve additive method combinations."""
    from habitat_llm.planner.rebound.planner_integration import (
        apply_rebound_termination_guard,
        bind_rebound_agents,
        observe_rebound_state,
        process_rebound_execution,
        prepare_rebound_replan,
    )

    config = planner.planner_config
    if config.get("smart_llm", {}).get("enabled", False):
        competing = [
            name for name, enabled in (
                ("phase_planning", config.get("use_task_decomposition", False)),
                ("cyclevla", config.get("use_cycle_vla", False)),
            ) if enabled
        ]
        if competing:
            raise ValueError(
                "SMART-LLM requires sole ownership of task decomposition and allocation; "
                f"enabled competing generators: {', '.join(competing)}"
            )
    planner.use_copal = bool(config.get("use_copal", False))
    planner.copal_config = config.get("copal", {})
    planner.copal_context_builder = None
    planner.error_translator = None
    planner.copal_recovery_metrics = None
    planner.inner_monologue_enabled = bool(config.get("inner_monologue", {}).get("enabled", False))
    planner.feedback_generator = None
    planner._last_feedback_was_failure = False
    planner.saycan_enabled = bool(config.get("saycan", {}).get("enabled", False))
    planner.saycan_analyzer = None
    planner.use_cycle_vla = bool(config.get("use_cycle_vla", False))
    planner.use_task_decomposition = bool(config.get("use_task_decomposition", False))
    planner.clare_enabled = bool(config.get("clare", {}).get("enabled", False))
    planner.clare_components = None

    # Evolution retrieval precedes Rebound detection; Rebound also observes
    # baseline episodes through its monitoring-only managers.
    methods = [
        PlannerMethod("evolution", {"before_replan": _prepare_evolution}),
        PlannerMethod("rebound", {
            "agents_changed": bind_rebound_agents,
            "before_step": observe_rebound_state,
            "before_replan": prepare_rebound_replan,
            "guard_termination": apply_rebound_termination_guard,
            "after_execution": process_rebound_execution,
        }),
    ]
    if planner.use_copal:
        from habitat_llm.planner.copal.planner_integration import (
            collect_copal_info,
            finalize_copal,
            initialize_copal,
            process_copal_feedback,
            record_copal_tokens,
            reset_copal,
        )
        methods.append(PlannerMethod("copal", {
            "initialize": initialize_copal,
            "reset": reset_copal,
            "after_generation": record_copal_tokens,
            "after_feedback": process_copal_feedback,
            "collect_info": collect_copal_info,
            "episode_end": finalize_copal,
        }))
    if planner.inner_monologue_enabled:
        from habitat_llm.planner.inno_mono.planner_integration import (
            collect_inner_monologue_info,
            initialize_inner_monologue,
            process_inner_monologue_execution,
            record_inner_monologue_thought,
            reset_inner_monologue,
        )
        methods.append(PlannerMethod("inner_monologue", {
            "initialize": initialize_inner_monologue,
            "reset": reset_inner_monologue,
            "after_plan": record_inner_monologue_thought,
            "after_execution": process_inner_monologue_execution,
            "collect_info": collect_inner_monologue_info,
        }))
    if planner.saycan_enabled:
        from habitat_llm.planner.saycan.planner_integration import (
            collect_saycan_info,
            generate_saycan,
            initialize_saycan,
            reset_saycan,
        )
        methods.append(PlannerMethod("saycan", {
            "initialize": initialize_saycan,
            "reset": reset_saycan,
            "collect_info": collect_saycan_info,
        }, generate=generate_saycan, generation_priority=0))
    if planner.use_task_decomposition:
        methods.append(PlannerMethod("phase_planning", generate=_generate_phase, generation_priority=1))
    if planner.use_cycle_vla:
        from habitat_llm.planner.cyclevla import reset_cycle_state, record_cycle_feedback
        methods.append(PlannerMethod("cyclevla", {
            "reset": reset_cycle_state,
            "after_feedback": record_cycle_feedback,
            "collect_info": _collect_cycle_info,
        }, generate=_generate_cycle, generation_priority=2))
    if planner.clare_enabled:
        from habitat_llm.planner.clare.planner_integration import (
            clare_record_episode,
            collect_clare_info,
            initialize_clare_method,
            observe_clare_task,
            process_clare_plan,
            reset_clare_episode,
        )
        methods.append(PlannerMethod("clare", {
            "initialize": initialize_clare_method,
            "reset": reset_clare_episode,
            "before_step": observe_clare_task,
            "after_plan": process_clare_plan,
            "episode_end": clare_record_episode,
            "collect_info": collect_clare_info,
        }))
    if config.get("smart_llm", {}).get("enabled", False):
        from habitat_llm.planner.smart_llm import (
            collect_smart_llm_info, generate_smart_llm, reset_smart_llm,
        )
        methods.append(PlannerMethod("smart_llm", {
            "initialize": reset_smart_llm,
            "reset": reset_smart_llm,
            "collect_info": collect_smart_llm_info,
        }, generate=generate_smart_llm, generation_priority=1))
    return PlannerMethodLifecycle(planner, methods)


def _prepare_evolution(planner, instruction, observations, planner_info, print_str):
    planner.refresh_evolution_overlay(instruction)


def _generate_phase(planner, instruction):
    from habitat_llm.planner.replan.phase_based_pipeline import run_phase_based_replan
    return run_phase_based_replan(planner, instruction, planner.env_interface, planner.planner_config.llm)


def _generate_cycle(planner, instruction):
    from habitat_llm.planner.cyclevla import run_cycle_pipeline
    return run_cycle_pipeline(planner, instruction, planner.env_interface, planner.planner_config.llm)


def _collect_cycle_info(planner, planner_info):
    from habitat_llm.planner.cyclevla import get_cycle_statistics
    planner_info.update(get_cycle_statistics(planner))
