"""Read task outcome evidence shared by ingestion and baseline estimation."""
from __future__ import annotations
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

def _get_info(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a usable ``info``-like mapping from a critic export record.

    Records may either wrap the actual info under ``info_snapshot`` or be flat.
    """
    if not isinstance(record, Mapping):
        return {}
    snap = record.get("info_snapshot")
    if isinstance(snap, Mapping):
        # Prefer the explicit snapshot but fall back to top-level fields for
        # things the flattener strips (e.g. ``task_percent_complete``).
        merged: Dict[str, Any] = dict(snap)
        for key in (
            "task_percent_complete",
            "proposition_satisfied_fraction",
            "task_state_success",
            "sim_step_count",
            "planning_step_count",
            "task_family",
        ):
            if key in record and key not in merged:
                merged[key] = record[key]
            elif key in record and merged.get(key) in (None, ""):
                merged[key] = record[key]
        return merged
    return record


def _clean_outcome_status(
    records: Sequence[Mapping[str, Any]],
) -> Tuple[bool, str]:
    """Validate that the clean trajectory reached the full task contract."""

    if not records:
        return False, "clean_trajectory_empty"
    final_info = _get_info(records[-1])
    required = (
        "task_state_success",
        "task_percent_complete",
        "proposition_satisfied_fraction",
    )
    values: Dict[str, float] = {}
    missing: List[str] = []
    invalid: List[str] = []
    for name in required:
        raw = final_info.get(name)
        if raw in (None, ""):
            missing.append(name)
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            invalid.append(name)
            continue
        if not math.isfinite(value):
            invalid.append(name)
            continue
        values[name] = value
    if missing:
        return False, "clean_outcome_missing:" + ",".join(missing)
    if invalid:
        return False, "clean_outcome_invalid:" + ",".join(invalid)
    incomplete = [name for name, value in values.items() if value < 1.0 - 1.0e-9]
    if incomplete:
        return False, "clean_task_not_complete:" + ",".join(incomplete)
    return True, ""
