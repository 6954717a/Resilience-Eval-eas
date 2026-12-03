"""Combine independent planner records while retaining method provenance."""

from collections.abc import Mapping


# These fields are keyed by agent throughout the runner's execution contract.
AGENT_FIELDS = frozenset({
    "prompts", "traces", "replanning_count", "replan_required", "replanned",
    "is_done", "thought", "high_level_actions", "responses", "agent_states",
    "agent_positions", "agent_collisions", "autofill_actions", "curr_graph",
})


def merge_planner_info(combined, planner_id, current):
    """Merge agent data and keep all method telemetry under its planner ID.

    Method fields may contain scalars, lists or nested dictionaries. Their
    identity is retained rather than assigning aggregation semantics here.
    """
    details = {}
    for key, value in current.items():
        if key in AGENT_FIELDS:
            if not isinstance(value, Mapping):
                raise TypeError(f"Planner field {key!r} must be an agent mapping")
            combined.setdefault(key, {}).update(value)
        elif key == "print":
            combined[key] = combined.get(key, "") + value
        else:
            details[key] = value
    combined.setdefault("planner_details", {})[planner_id] = details
    # This fault signal drives OnlineReboundTracker in the runner.
    if "_rebound_detector_faults" in details:
        combined["_rebound_detector_faults"] = sorted({
            fault
            for detail in combined["planner_details"].values()
            for fault in detail.get("_rebound_detector_faults", [])
        })
        combined["_rebound_detector_step"] = max(
            int(detail.get("_rebound_detector_step", 0))
            for detail in combined["planner_details"].values()
        )
    for field in ("termination_reason", "stall_reason"):
        reasons = {
            uid: detail[field]
            for uid, detail in combined["planner_details"].items()
            if detail.get(field)
        }
        if reasons:
            combined[field] = "; ".join(f"agent {uid}: {reason}" for uid, reason in reasons.items())
