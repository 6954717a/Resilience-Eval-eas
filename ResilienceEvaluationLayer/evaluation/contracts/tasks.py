"""Task families and encoder feature categories shared across evaluation layers."""
from __future__ import annotations
from typing import Any, Dict, Mapping

TASK_FAMILY_PRIORITY = (
    "mixed_temporal",
    "object_state",
    "spatial_relation",
    "room_transfer",
    "placement_only",
    "other",
)

_OBJECT_STATE_FUNCTIONS = {
    "is_clean",
    "is_dirty",
    "is_filled",
    "is_empty",
    "is_powered_on",
    "is_powered_off",
}

_SPATIAL_RELATION_FUNCTIONS = {"is_next_to"}

_ROOM_TRANSFER_FUNCTIONS = {"is_in_room"}

_PLACEMENT_FUNCTIONS = {"is_on_top", "is_inside", "is_on_floor"}

STATE_ENCODER_CATEGORY_NAMES = (
    "instruction",
    "task-object grounding",
    "target/receptacle grounding",
    "room grounding",
    "agent kinematics",
    "object spatial state",
    "visibility/count",
    "holding/manipulation",
    "progress/outcome",
    "object-state affordance",
    "padding/noise",
)

NUMERICAL_FEATURE_CATEGORY_HINTS = {
    "agent_pos_x": "agent kinematics",
    "agent_pos_y": "agent kinematics",
    "agent_pos_z": "agent kinematics",
    "agent_yaw": "agent kinematics",
    "agent2_pos_x": "agent kinematics",
    "agent2_pos_y": "agent kinematics",
    "agent2_pos_z": "agent kinematics",
    "agent2_yaw": "agent kinematics",
    "task_progress": "progress/outcome",
    "proposition_satisfied_fraction": "progress/outcome",
    "min_task_obj_dist_norm": "object spatial state",
    "mean_task_obj_dist_norm": "object spatial state",
    "min_agent_target_dist_norm": "object spatial state",
    "min_obj_target_dist_norm": "object spatial state",
    "mean_obj_target_dist_norm": "object spatial state",
    "task_object_fraction_at_target": "progress/outcome",
    "task_object_count_norm": "task-object grounding",
    "task_target_count_norm": "target/receptacle grounding",
    "task_entity_count_norm": "task-object grounding",
    "task_room_count_norm": "room grounding",
    "task_proposition_count_norm": "progress/outcome",
    "task_object_visible_fraction": "visibility/count",
    "task_target_visible_fraction": "visibility/count",
    "task_object_visible_count_norm": "visibility/count",
    "task_target_visible_count_norm": "visibility/count",
    "any_agent_holding": "holding/manipulation",
    "any_agent_holding_task_object": "holding/manipulation",
    "primary_agent_holding": "holding/manipulation",
    "primary_agent_holding_task_object": "holding/manipulation",
    "held_task_object_fraction": "holding/manipulation",
    "min_agent_target_dist_when_holding_norm": "holding/manipulation",
    "action_history_count_norm": "progress/outcome",
}

def _episode_get(episode: Any, key: str, default: Any = None) -> Any:
    if isinstance(episode, Mapping):
        return episode.get(key, default)
    return getattr(episode, key, default)


def _constraint_to_mapping(constraint: Any) -> Dict[str, Any]:
    if isinstance(constraint, Mapping):
        return dict(constraint)

    result: Dict[str, Any] = {}
    constraint_type = getattr(constraint, "type", None)
    if constraint_type is not None:
        result["type"] = constraint_type
    elif constraint is not None:
        result["type"] = constraint.__class__.__name__

    args = getattr(constraint, "args", None)
    if args is not None:
        result["args"] = dict(args)
    return result


def _proposition_function_name(prop: Any) -> str:
    if isinstance(prop, Mapping):
        return str(prop.get("function_name", ""))
    return str(getattr(prop, "function_name", ""))


def infer_task_family(episode: Any) -> str:
    """
    Infer a canonical task family for an episode.

    Priority:
      mixed_temporal > object_state > spatial_relation > room_transfer > placement_only
    """
    constraints = _episode_get(episode, "evaluation_constraints", []) or []
    propositions = _episode_get(episode, "evaluation_propositions", []) or []

    for constraint in constraints:
        constraint_dict = _constraint_to_mapping(constraint)
        if constraint_dict.get("type") != "TemporalConstraint":
            continue
        dag_edges = constraint_dict.get("args", {}).get("dag_edges", []) or []
        if len(dag_edges) > 0:
            return "mixed_temporal"

    proposition_names = {_proposition_function_name(prop) for prop in propositions}
    if proposition_names & _OBJECT_STATE_FUNCTIONS:
        return "object_state"
    if proposition_names & _SPATIAL_RELATION_FUNCTIONS:
        return "spatial_relation"
    if proposition_names & _ROOM_TRANSFER_FUNCTIONS:
        return "room_transfer"
    if proposition_names and proposition_names.issubset(_PLACEMENT_FUNCTIONS):
        return "placement_only"
    return "other"


def classify_feature_category(feature_name: str) -> str:
    if feature_name.startswith("pad_"):
        return "padding/noise"
    return NUMERICAL_FEATURE_CATEGORY_HINTS.get(feature_name, "padding/noise")


def category_template(default_value: Any = 0) -> Dict[str, Any]:
    return {name: default_value for name in STATE_ENCODER_CATEGORY_NAMES}
