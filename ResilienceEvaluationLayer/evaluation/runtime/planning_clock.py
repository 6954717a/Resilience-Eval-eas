"""Runner-owned timing shared by planner logs and critic transitions."""

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class PlanningClock:
    """Track the latest joint planning decision within one episode."""

    last_replan_sim_step: int = 0

    def stamp(
        self,
        planner_info: Dict[str, Any],
        *,
        sim_step_count: int,
        loop_step_count: int,
    ) -> None:
        """Attach timing at decision creation, before its actions execute."""
        sim_step = int(sim_step_count)
        replanned = planner_info.get("replanned", {})
        if any(replanned.values()):
            self.last_replan_sim_step = sim_step
        planner_info.update(
            sim_step_count=sim_step,
            total_step_count=int(loop_step_count),
            last_replan_sim_step=self.last_replan_sim_step,
        )


def reward_shaping_context(info: Dict[str, Any], planner: Any) -> Dict[str, Any]:
    """Combine the runner's clock with recovery state from every planner."""
    context = dict(info)
    planners = planner.values() if isinstance(planner, dict) else (planner,)
    managers = [
        manager
        for current in planners
        for manager in getattr(current, "rebound_managers", {}).values()
    ]
    if managers:
        context["rebound_recovery_active"] = any(
            manager.recovery_in_progress for manager in managers
        )
        context["rebound_tags"] = sorted({
            tag for manager in managers for tag in manager.active_recovery_types
        })
    return context
