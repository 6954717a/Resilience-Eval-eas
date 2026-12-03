"""Pure transition compaction and record helpers shared by Critic exports."""
from __future__ import annotations
import re
from typing import Any, Dict, List, Mapping, Optional
from habitat_llm.evaluation.contracts.outcome import (proposition_outcome_from_info)

def _task_related_names(task_context: Mapping[str, Any]) -> List[str]:
    names = set()
    for key in (
        "objects",
        "entities",
        "receptacles",
        "rooms",
        "source_furniture_names",
        "source_allowed_regions",
    ):
        for value in (task_context.get(key, []) or []):
            if value:
                names.add(str(value))
    return sorted(names)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _info_sim_step_count( info: Optional[Dict[str, Any]]) -> int:
    if not isinstance(info, dict):
        return 0
    if "sim_step_count" in info:
        return _safe_int(info.get("sim_step_count"), 0)
    return _safe_int(info.get("step_count"), 0)


def _info_loop_step_count( info: Optional[Dict[str, Any]]) -> int:
    if not isinstance(info, dict):
        return 0
    if "loop_step_count" in info:
        return _safe_int(info.get("loop_step_count"), 0)
    return _safe_int(info.get("step_count"), 0)


def _info_planning_step_count( info: Optional[Dict[str, Any]]) -> int:
    if not isinstance(info, dict):
        return 0
    return _safe_int(info.get("planning_step_count"), 0)


def _info_progress( info: Optional[Dict[str, Any]]) -> float:
    if not isinstance(info, dict):
        return 0.0
    return _safe_float(info.get("task_percent_complete"), 0.0)


def _action_to_text(action: Any) -> str:
    if isinstance(action, dict):
        parts = []
        for agent_id, payload in sorted(action.items(), key=lambda item: str(item[0])):
            if isinstance(payload, tuple):
                parts.append(f"{agent_id}:{payload[0]}[{payload[1]}]")
            else:
                parts.append(f"{agent_id}:{payload}")
        return "; ".join(parts)
    if isinstance(action, tuple):
        if len(action) >= 2:
            return f"{action[0]}[{action[1]}]"
        return str(action[0])
    if isinstance(action, list):
        return "; ".join(str(item) for item in action)
    return str(action)


def _recent_action_text( info: Optional[Dict[str, Any]]) -> str:
    if not isinstance(info, dict):
        return ""
    action_history = info.get("action_history", []) or []
    if action_history:
        last_action = action_history[-1]
        if isinstance(last_action, Mapping):
            action_payload = last_action.get("action", last_action)
        else:
            action_payload = getattr(last_action, "action", last_action)
        return _action_to_text(action_payload)
    return ""


def _recent_response_text( info: Optional[Dict[str, Any]]) -> str:
    if not isinstance(info, dict):
        return ""
    action_history = info.get("action_history", []) or []
    if action_history:
        last_action = action_history[-1]
        if isinstance(last_action, Mapping):
            response = last_action.get("response")
        else:
            response = getattr(last_action, "response", None)
        if response not in (None, ""):
            return str(response)
    action_responses = info.get("action_responses", {}) or {}
    if isinstance(action_responses, Mapping):
        values = [str(value) for value in action_responses.values() if value not in (None, "")]
        if values:
            return " | ".join(values[:2])
    return ""


def _summarize_proposition_tracker(
    info: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return proposition_outcome_from_info(info).info_fields(
        include_tracker=True
    )


def _sanitize_analysis_name(value: Any, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return text.strip("._") or fallback


def _compact_transition_info(
    info: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Retain only fields required by Stability, StageBaseline and LLM summaries."""
    if not isinstance(info, Mapping):
        return {}
    compact: Dict[str, Any] = {}
    for key in (
        "episode_id",
        "episode_filename",
        "task_instruction",
        "policy_instruction",
        "reward_instruction",
        "canonical_instruction",
        "task_percent_complete",
        "task_state_success",
        "step_count",
        "sim_step_count",
        "loop_step_count",
        "planning_step_count",
        "last_replan_sim_step",
        "action_history_count",
        "task_family",
        "analysis_export_enabled",
        "counterfactual_name",
        "occluded_category",
        "perturbation_requested",
        "perturbation_realized",
        "perturbation_valid",
        "perturbation_reason",
    ):
        if key in info:
            compact[key] = info[key]

    outcome = proposition_outcome_from_info(info)
    compact.update(outcome.info_fields(include_tracker=False))

    action_history = info.get("action_history", []) or []
    if action_history:
        last_action = action_history[-1]
        if isinstance(last_action, Mapping):
            compact["action_history"] = [
                {
                    key: last_action.get(key)
                    for key in (
                        "action",
                        "response",
                        "timestamp",
                        "agent_uid",
                    )
                    if key in last_action
                }
            ]
        else:
            compact["action_history"] = [
                {
                    "action": getattr(last_action, "action", None),
                    "response": getattr(last_action, "response", ""),
                    "timestamp": getattr(last_action, "timestamp", None),
                    "agent_uid": getattr(last_action, "agent_uid", None),
                }
            ]
    action_responses = info.get("action_responses", {}) or {}
    if isinstance(action_responses, Mapping):
        compact["action_responses"] = {
            str(key): value
            for key, value in action_responses.items()
            if value not in (None, "")
        }
    return compact


def _build_encode_info(
    info: Optional[Dict[str, Any]],
    state_kind: str,
    task_family: str,
) -> Optional[Dict[str, Any]]:
    if info is None:
        return None
    encode_info = dict(info)
    encode_info["state_kind"] = state_kind
    encode_info["task_family"] = task_family
    return encode_info


def _extract_task_context_snapshot(
    world_state: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(world_state, dict):
        return {}
    task_context = world_state.get("task_context", {}) or {}
    if isinstance(task_context, Mapping):
        return dict(task_context)
    return {}


def snapshot_info(
    info: Optional[Dict[str, Any]],
    mode: str = "compact",
) -> Optional[Dict[str, Any]]:
    if not isinstance(info, dict):
        return None
    if mode == "none":
        return None
    if mode == "full":
        return dict(info)

    action_history = info.get("action_history", []) or []
    proposition_summary = _summarize_proposition_tracker(info)
    compact_info = {
        "episode_id": info.get("episode_id"),
        "episode_filename": info.get("episode_filename"),
        "task_instruction": info.get("task_instruction"),
        "policy_instruction": info.get(
            "policy_instruction", info.get("task_instruction")
        ),
        "reward_instruction": info.get(
            "reward_instruction", info.get("task_instruction")
        ),
        "canonical_instruction": info.get(
            "canonical_instruction",
            info.get("reward_instruction", info.get("task_instruction")),
        ),
        "task_percent_complete": float(info.get("task_percent_complete", 0.0)),
        "task_state_success": float(info.get("task_state_success", 0.0)),
        "step_count": _info_sim_step_count(info),
        "sim_step_count": _info_sim_step_count(info),
        "loop_step_count": _info_loop_step_count(info),
        "planning_step_count": info.get("planning_step_count", 0),
        "last_replan_sim_step": info.get("last_replan_sim_step"),
        "task_family": info.get("task_family"),
        "action_history_count": _safe_int(
            info.get("action_history_count", len(action_history)), 0
        ),
        "recent_action": _recent_action_text(info),
        "recent_response": _recent_response_text(info),
        **proposition_summary,
    }
    counterfactual_name = info.get("counterfactual_name")
    if counterfactual_name:
        compact_info["counterfactual_name"] = counterfactual_name
    occluded_category = info.get("occluded_category")
    if occluded_category:
        compact_info["occluded_category"] = occluded_category
    return compact_info


def snapshot_world_state(
    world_state: Optional[Dict[str, Any]],
    mode: str = "compact",
) -> Optional[Dict[str, Any]]:
    if not isinstance(world_state, dict):
        return None
    if mode == "none":
        return None
    if mode == "full":
        return world_state

    task_context = dict(world_state.get("task_context", {}) or {})
    task_names = set(_task_related_names(task_context))
    agent_holdings = dict(world_state.get("agent_holdings", {}) or {})
    held_names = {
        str(payload.get("held_object"))
        for payload in agent_holdings.values()
        if isinstance(payload, dict) and payload.get("held_object")
    }
    object_positions = dict(world_state.get("object_positions", {}) or {})
    furniture_positions = dict(world_state.get("furniture_positions", {}) or {})
    keep_object_names = set(str(name) for name in (task_context.get("objects", []) or []))
    keep_object_names.update(str(name) for name in (task_context.get("entities", []) or []))
    keep_object_names.update(held_names)
    keep_furniture_names = set(str(name) for name in (task_context.get("receptacles", []) or []))
    keep_furniture_names.update(str(name) for name in (task_context.get("source_furniture_names", []) or []))
    keep_furniture_names.update(str(name) for name in (task_context.get("rooms", []) or []))

    compact_state = {
        "task_context": task_context,
        "agent_poses": dict(world_state.get("agent_poses", {}) or {}),
        "agent_holdings": agent_holdings,
        "object_positions": {
            str(name): value
            for name, value in object_positions.items()
            if str(name) in keep_object_names or str(name) in task_names
        },
        "furniture_positions": {
            str(name): value
            for name, value in furniture_positions.items()
            if str(name) in keep_furniture_names or str(name) in task_names
        },
    }
    snapshot = world_state.get("object_state_snapshot", {})
    if snapshot and task_context.get("episode_object_states"):
        compact_state["object_state_snapshot"] = snapshot
    return compact_state

