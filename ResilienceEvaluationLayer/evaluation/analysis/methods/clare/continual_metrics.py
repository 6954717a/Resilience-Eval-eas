"""Evidence-based CLARE metrics with an explicit task-by-learning-stage matrix."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path


@dataclass
class ContinualMetricsTracker:
    """Paper AUC/FWT/NBT use held-out stage evaluations in percentage points."""
    task_order: list[str] = field(default_factory=list)
    stage_results: dict[tuple[int, str], float] = field(default_factory=dict)
    task_performance: dict[str, list[float]] = field(default_factory=dict)
    routing_log: list[dict] = field(default_factory=list)
    expansion_log: list[dict] = field(default_factory=list)

    def record_learning_task(self, task_id: str) -> None:
        if task_id not in self.task_order:
            self.task_order.append(task_id)

    def record_stage_evaluation(self, stage: int, task_id: str, success_rate: float) -> None:
        """Record a held-out task success rate after a zero-based learning stage."""
        if task_id not in self.task_order:
            raise ValueError("CLARE stage evaluation requires a registered learning task")
        if stage < self.task_order.index(task_id) or stage >= len(self.task_order):
            raise ValueError("CLARE evaluation stage must include the evaluated task")
        rate = float(success_rate)
        if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
            raise ValueError("CLARE stage success rate must lie in [0, 1]")
        self.stage_results[stage, task_id] = rate

    def record_task_result(self, task_id: str, success: bool) -> None:
        self.task_performance.setdefault(task_id, []).append(float(bool(success)))

    def record_routing(self, instruction, matched_id, is_ood, confidence, ground_truth_id=None) -> None:
        self.routing_log.append({
            "instruction": instruction, "matched_id": matched_id, "is_ood": is_ood,
            "support_score": confidence, "ground_truth_id": ground_truth_id,
        })

    def record_expansion(self, task_id: str, n_demos: int) -> None:
        self.expansion_log.append({"task_id": task_id, "observed_episodes": n_demos})

    def _complete_matrix(self) -> bool:
        return bool(self.task_order) and all(
            (stage, task) in self.stage_results
            for index, task in enumerate(self.task_order)
            for stage in range(index, len(self.task_order))
        )

    def compute_auc(self) -> float | None:
        if not self._complete_matrix():
            return None
        total = len(self.task_order)
        return 100.0 * sum(
            sum(self.stage_results[stage, task] for stage in range(index, total)) / (total - index)
            for index, task in enumerate(self.task_order)
        ) / total

    def compute_fwt(self) -> float | None:
        # CLARE paper section V-A3 defines FWT as mean post-learning diagonal.
        if not self.task_order or any(
            (index, task) not in self.stage_results for index, task in enumerate(self.task_order)
        ):
            return None
        return 100.0 * sum(
            self.stage_results[index, task] for index, task in enumerate(self.task_order)
        ) / len(self.task_order)

    def compute_nbt(self) -> float | None:
        total = len(self.task_order)
        if total < 2 or not self._complete_matrix():
            return None
        return 100.0 * sum(
            sum(
                self.stage_results[index, task] - self.stage_results[stage, task]
                for stage in range(index + 1, total)
            ) / (total - index - 1)
            for index, task in enumerate(self.task_order[:-1])
        ) / (total - 1)

    def compute_bwt(self) -> float | None:
        """Signed final-stage BWT, reported separately from the paper's NBT."""
        total = len(self.task_order)
        if total < 2 or not self._complete_matrix():
            return None
        return 100.0 * sum(
            self.stage_results[total - 1, task] - self.stage_results[index, task]
            for index, task in enumerate(self.task_order[:-1])
        ) / (total - 1)

    def compute_routing_accuracy(self) -> float | None:
        labelled = [row for row in self.routing_log if row["ground_truth_id"] is not None]
        if not labelled:
            return None
        return sum(row["matched_id"] == row["ground_truth_id"] for row in labelled) / len(labelled)

    def compute_average_performance(self) -> float | None:
        outcomes = [value for history in self.task_performance.values() for value in history]
        return sum(outcomes) / len(outcomes) if outcomes else None

    def get_summary(self) -> dict:
        auc, fwt, nbt, bwt = self.compute_auc(), self.compute_fwt(), self.compute_nbt(), self.compute_bwt()
        accuracy = self.compute_routing_accuracy()
        return {
            "clare_auc": auc, "clare_fwt": fwt, "clare_nbt": nbt, "clare_bwt": bwt,
            "clare_stage_metrics_valid": self._complete_matrix(),
            "clare_fwt_valid": fwt is not None, "clare_nbt_valid": nbt is not None,
            "clare_stage_metric_units": "percentage_points",
            "clare_stage_metrics_missing_reason": "" if self._complete_matrix() else "held_out_stage_matrix_required",
            "clare_routing_accuracy": accuracy,
            "clare_routing_accuracy_valid": accuracy is not None,
            "clare_avg_performance": self.compute_average_performance(),
            "clare_total_routings": len(self.routing_log),
            "clare_total_expansions": len(self.expansion_log),
            "clare_ood_rate": sum(row["is_ood"] for row in self.routing_log) / len(self.routing_log) if self.routing_log else 0.0,
        }


def log_clare_metrics(info, metrics_tracker, output_dir, episode_filename, env_interface=None) -> str:
    summary = metrics_tracker.get_summary()
    info.update(summary)
    path = Path(output_dir) / "analyses" / "clare" / f"clare_metrics_{episode_filename}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "episode_filename": episode_filename, "summary": summary,
        "task_order": metrics_tracker.task_order,
        "stage_results": [
            {"stage": stage, "task_id": task, "success_rate": rate}
            for (stage, task), rate in sorted(metrics_tracker.stage_results.items())
        ],
        "observed_outcomes": metrics_tracker.task_performance,
        "routing_log": metrics_tracker.routing_log, "expansion_log": metrics_tracker.expansion_log,
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return str(path)
