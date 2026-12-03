"""SayCan policy and diagnostics in the shared planner lifecycle."""


def initialize_saycan(planner) -> None:
    config = planner.planner_config
    competing = [name for name, enabled in (
        ("CycleVLA", config.get("use_cycle_vla", False)),
        ("phase planning", config.get("use_task_decomposition", False)),
        ("SMART-LLM", config.get("smart_llm", {}).get("enabled", False)),
    ) if enabled]
    if competing:
        raise ValueError(
            "SayCan requires one action generator; choose SayCan or "
            + ", ".join(competing) + "."
        )

    from habitat_llm.evaluation.analysis.methods.saycan.saycan_analyzer import (SayCanAnalyzer)
    from habitat_llm.planner.saycan.policy import SayCanPolicy

    config = planner.planner_config.get("saycan", {})
    analyzer_config = dict(config.get("analyzer", config))
    analyzer_config.setdefault("enabled", True)
    planner.saycan_analyzer = SayCanAnalyzer(config=analyzer_config)
    planner.saycan_policy = SayCanPolicy(config, planner.env_interface)


def reset_saycan(planner) -> None:
    planner.saycan_analyzer.reset()
    planner.saycan_policy.reset()


def collect_saycan_info(planner, planner_info) -> None:
    planner_info["saycan_data"] = planner.saycan_analyzer.get_statistics()
    if planner.saycan_analyzer.step_data:
        planner_info["saycan_decision"] = planner.saycan_analyzer.step_data[-1].to_dict()

    planner_info["saycan"] = {
        "method": "saycan",
        "language_score": "conditional_token_log_likelihood",
        "affordance_score": "saycan",
        "acting_agent_id": planner.agents[0].uid,
    }


def generate_saycan(planner, instruction):
    return planner.saycan_policy.generate(planner)
