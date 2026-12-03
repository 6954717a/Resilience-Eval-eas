#!/usr/bin/env python3

"""Publish planner histories and optional detailed trace artifacts."""

import logging
import os
import pickle
from typing import Any, Dict, List, Optional

from habitat_llm.evaluation.exports.io import write_json

logger = logging.getLogger(__name__)

def export_planner_data(
    output_dir: str,
    episode_filename: str,
    agents: Dict[int, Any],
    planner_infos: List[Dict[str, Any]],
    current_instruction: str,
    action_history: Dict[int, Any],
    state_history: Dict[int, Any],
    log_detailed_traces: bool,
    canonical_instruction: Optional[str] = None,
    policy_instruction: Optional[str] = None,
) -> None:
    """
    Logs planner data including prompts, traces, and other info to files.
    """
    latest_info = planner_infos[-1] if planner_infos else {}

    for agent in agents.values():
        if "prompts" in latest_info:
            file_path_prompts = os.path.join(
                output_dir,
                "prompts",
                str(agent.uid),
                f"prompt-{episode_filename}-{str(agent.uid)}.txt",
            )
            os.makedirs(os.path.dirname(file_path_prompts), exist_ok=True)
            with open(file_path_prompts, "w", encoding="utf-8") as file:
                file.write(latest_info["prompts"][agent.uid])

        if "traces" in latest_info:
            file_path_traces = os.path.join(
                output_dir,
                "traces",
                str(agent.uid),
                f"trace-{episode_filename}-{str(agent.uid)}.txt",
            )
            os.makedirs(os.path.dirname(file_path_traces), exist_ok=True)
            with open(file_path_traces, "w", encoding="utf-8") as file:
                file.write(latest_info["traces"][agent.uid])

    file_path_json = os.path.join(
        output_dir,
        "planner-log",
        f"planner-log-{episode_filename}.json",
    )

    if "actions_per_agent" in latest_info:
        actions_per_agent_path = os.path.join(
            output_dir,
            f"plan/{episode_filename}.txt",
        )
        os.makedirs(os.path.dirname(actions_per_agent_path), exist_ok=True)
        with open(actions_per_agent_path, "w", encoding="utf-8") as file:
            file.write(str(latest_info["actions_per_agent"]))

    os.makedirs(os.path.dirname(file_path_json), exist_ok=True)

    resolved_policy_instruction = policy_instruction or current_instruction
    resolved_canonical_instruction = (
        canonical_instruction or resolved_policy_instruction
    )
    planner_log: Dict[str, Any] = {
        # Keep the legacy ``task`` field as the planner-visible instruction.
        "task": resolved_policy_instruction,
        "policy_instruction": resolved_policy_instruction,
        "canonical_instruction": resolved_canonical_instruction,
        "reward_instruction": resolved_canonical_instruction,
        "steps": [],
    }

    keys_to_exclude = ["prompts", "traces", "print", "print_no_tags"]
    for i, planner_info in enumerate(planner_infos):
        step_info = {
            k: v
            for k, v in sorted(planner_info.items())
            if k not in keys_to_exclude
        }
        step_info["log_index"] = i
        planner_log["steps"].append(step_info)

    write_json(file_path_json, planner_log)
    logger.info("Planner log saved: %s", file_path_json)

    if log_detailed_traces:
        export_detailed_traces(
            output_dir,
            episode_filename,
            current_instruction,
            action_history,
            state_history,
            canonical_instruction=resolved_canonical_instruction,
            policy_instruction=resolved_policy_instruction,
        )

def export_detailed_traces(
    output_dir: str,
    episode_filename: str,
    current_instruction: str,
    action_history: Dict[int, Any],
    state_history: Dict[int, Any],
    canonical_instruction: Optional[str] = None,
    policy_instruction: Optional[str] = None,
) -> None:
    """
    Save detailed traces to a pickle file containing instruction, action history and state history.
    """
    file_path_detailed_trace = os.path.join(
        output_dir,
        "detailed_traces",
        f"detailed_trace-{episode_filename}.pkl",
    )
    resolved_policy_instruction = policy_instruction or current_instruction
    resolved_canonical_instruction = (
        canonical_instruction or resolved_policy_instruction
    )
    result = {
        # Compatibility alias for existing trace readers.
        "instruction": resolved_policy_instruction,
        "policy_instruction": resolved_policy_instruction,
        "canonical_instruction": resolved_canonical_instruction,
        "reward_instruction": resolved_canonical_instruction,
        "action_history": action_history,
        "state_history": state_history,
    }

    os.makedirs(os.path.dirname(file_path_detailed_trace), exist_ok=True)
    with open(file_path_detailed_trace, "wb") as file:
        pickle.dump(result, file)
    logger.info("Detailed traces saved: %s", file_path_detailed_trace)

