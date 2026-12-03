"""StageBaseline accumulator."""
from __future__ import annotations
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from ..domain.stability_features import STABILITY_FEATURE_NAMES

if TYPE_CHECKING:
    from .estimator import _StepDerivatives, StageBaselineEstimator

from ..domain.constants import (
    DEFAULT_FORMAL_MIN_TRAJECTORIES,
    DEFAULT_FORMAL_MIN_TRANSITIONS,
)
from ..domain.models import StageBaseline, StageBaselineDim
from .statistics import (
    _median_positive,
    _median,
    _normalized_trajectory_provenance,
    _duplicate_episode_seed_records,
    _recovery_sufficient_statistics,
    _oas_from_sufficient_statistics,
)


logger = logging.getLogger(__name__)


class _Accumulator:
    """Internal per-anchor sample accumulator used by the estimator."""

    __slots__ = (
        "tau",
        "T_pln",
        "T_per",
        "T_coord",
        "T_nav",
        "T_man",
        "T_redo",
        "dp_pos",
        "dq_pos",
        "dp_neg",
        "dq_neg",
        "risk",
        "remaining",
        "remaining_task",
        "remaining_task_trajectory_ids",
        "dt_plan",
        "dt_sim",
        "raw_d_plan",
        "raw_d_sim",
        "has_wait",
        "dt_runtime",
        "v_pln",
        "v_per",
        "v_coord",
        "cognitive_validity",
        "stability_vectors",
        "trajectory_ids",
        "seed_ids",
        "source_hashes",
        "trajectory_provenance",
    )

    def __init__(self) -> None:
        self.tau: List[float] = []
        self.T_pln: List[float] = []
        self.T_per: List[float] = []
        self.T_coord: List[float] = []
        self.T_nav: List[float] = []
        self.T_man: List[float] = []
        self.T_redo: List[float] = []
        self.dp_pos: List[float] = []
        self.dq_pos: List[float] = []
        self.dp_neg: List[float] = []
        self.dq_neg: List[float] = []
        self.risk: List[float] = []
        self.remaining: List[int] = []
        self.remaining_task: List[float] = []
        self.remaining_task_trajectory_ids: List[str] = []
        self.dt_plan: List[float] = []
        self.dt_sim: List[float] = []
        self.raw_d_plan: List[float] = []
        self.raw_d_sim: List[float] = []
        self.has_wait: List[bool] = []
        self.dt_runtime: List[float] = []
        self.v_pln: List[float] = []
        self.v_per: List[float] = []
        self.v_coord: List[float] = []
        self.cognitive_validity: List[float] = []
        self.stability_vectors: List[List[float]] = []
        self.trajectory_ids: set[str] = set()
        self.seed_ids: set[int] = set()
        self.source_hashes: set[str] = set()
        self.trajectory_provenance: Dict[str, Dict[str, Any]] = {}

    def add(
        self,
        step: _StepDerivatives,
        estimator: StageBaselineEstimator,
        *,
        trajectory_id: Optional[str] = None,
        episode_id: Optional[str] = None,
        seed: Optional[int] = None,
        source_hash: Optional[str] = None,
    ) -> None:
        # τ^*: step-duration sample
        self.tau.append(step.dt_sim)
        # Cognitive work (events × nominal per-event times)
        self.T_pln.append((1.0 if step.replan_event else 0.0) * estimator.tau_pln)
        self.T_per.append((1.0 if step.response_event else 0.0) * estimator.tau_per)
        # Coordination is an event edge, not time spent under a modality label.
        # In particular, Wait is represented as an idle/gap diagnostic.
        coord_weight = 1.0 if step.v_coord > 0.0 else 0.0
        self.T_coord.append(coord_weight * estimator.tau_coord)
        # Physical work: attribute dt_sim fully to the active modality
        if step.anchor.modality == "navigation":
            self.T_nav.append(step.dt_sim)
            self.T_man.append(0.0)
        elif step.anchor.modality == "manipulation":
            self.T_nav.append(0.0)
            self.T_man.append(step.dt_sim)
        else:
            self.T_nav.append(0.0)
            self.T_man.append(0.0)
        self.T_redo.append(step.dt_sim if step.redo_event else 0.0)
        # Progress / proposition positive deltas and risk
        self.dp_pos.append(max(0.0, step.dp))
        self.dq_pos.append(max(0.0, step.dq))
        self.dp_neg.append(max(0.0, -step.dp))
        self.dq_neg.append(max(0.0, -step.dq))
        self.risk.append(max(0.0, step.r))
        # Remaining stage-local steps (for W_rem_seg estimation)
        self.remaining.append(int(step.remaining_stage_steps))
        # Remaining clean-continuation steps to task closure (for W_rem*).
        self.remaining_task.append(float(step.remaining_task_work))
        self.remaining_task_trajectory_ids.append(str(trajectory_id or "unknown"))
        # Dimension-aware nominals
        self.dt_plan.append(max(1.0, step.d_plan if step.d_plan > 0 else 1.0))
        self.dt_sim.append(max(0.0, step.dt_sim))
        self.raw_d_plan.append(max(0.0, step.d_plan))
        self.raw_d_sim.append(max(0.0, step.d_sim))
        self.has_wait.append(bool(step.has_wait))
        self.dt_runtime.append(max(0.0, step.dt_runtime))
        # Cognitive volumes
        self.v_pln.append(max(0.0, step.v_pln))
        self.v_per.append(max(0.0, step.v_per))
        self.v_coord.append(max(0.0, step.v_coord))
        self.cognitive_validity.append(
            min(1.0, max(0.0, float(step.cognitive_validity)))
        )
        if step.stability_vector is not None:
            self.stability_vectors.append(list(step.stability_vector))
        if trajectory_id:
            normalized_trajectory_id = str(trajectory_id)
            self.trajectory_ids.add(normalized_trajectory_id)
            provenance = {
                "episode_id": str(episode_id or ""),
                "seed": int(seed) if seed is not None else None,
                "source_hash": str(source_hash or ""),
            }
            existing_provenance = self.trajectory_provenance.get(
                normalized_trajectory_id
            )
            if (
                existing_provenance is not None
                and existing_provenance != provenance
            ):
                raise ValueError(
                    "Conflicting provenance for clean trajectory "
                    f"{normalized_trajectory_id}"
                )
            self.trajectory_provenance[normalized_trajectory_id] = provenance
        if seed is not None:
            self.seed_ids.add(int(seed))
        if source_hash:
            self.source_hashes.add(str(source_hash))

    def merge(self, other: "_Accumulator") -> None:
        self.tau.extend(other.tau)
        self.T_pln.extend(other.T_pln)
        self.T_per.extend(other.T_per)
        self.T_coord.extend(other.T_coord)
        self.T_nav.extend(other.T_nav)
        self.T_man.extend(other.T_man)
        self.T_redo.extend(other.T_redo)
        self.dp_pos.extend(other.dp_pos)
        self.dq_pos.extend(other.dq_pos)
        self.dp_neg.extend(other.dp_neg)
        self.dq_neg.extend(other.dq_neg)
        self.risk.extend(other.risk)
        self.remaining.extend(other.remaining)
        self.remaining_task.extend(other.remaining_task)
        self.remaining_task_trajectory_ids.extend(other.remaining_task_trajectory_ids)
        self.dt_plan.extend(other.dt_plan)
        self.dt_sim.extend(other.dt_sim)
        self.raw_d_plan.extend(other.raw_d_plan)
        self.raw_d_sim.extend(other.raw_d_sim)
        self.has_wait.extend(other.has_wait)
        self.dt_runtime.extend(other.dt_runtime)
        self.v_pln.extend(other.v_pln)
        self.v_per.extend(other.v_per)
        self.v_coord.extend(other.v_coord)
        self.cognitive_validity.extend(other.cognitive_validity)
        self.stability_vectors.extend(other.stability_vectors)
        self.trajectory_ids.update(other.trajectory_ids)
        self.seed_ids.update(other.seed_ids)
        self.source_hashes.update(other.source_hashes)
        for trajectory_id, provenance in other.trajectory_provenance.items():
            existing = self.trajectory_provenance.get(trajectory_id)
            if existing is not None and existing != provenance:
                raise ValueError(
                    "Conflicting provenance for clean trajectory "
                    f"{trajectory_id}"
                )
            self.trajectory_provenance[trajectory_id] = dict(provenance)

    def finalize(
        self,
        key: Tuple[str, int, str],
        *,
        formal_min_trajectories: int = DEFAULT_FORMAL_MIN_TRAJECTORIES,
        formal_min_transitions: int = DEFAULT_FORMAL_MIN_TRANSITIONS,
        stage_remaining_work_by_trajectory: Optional[Mapping[str, float]] = None,
        stage_trajectory_provenance: Optional[
            Mapping[str, Mapping[str, Any]]
        ] = None,
        W_rem_star_by_episode_stage: Optional[
            Mapping[str, Mapping[int, float]]
        ] = None,
        W_rem_support_by_episode_stage: Optional[
            Mapping[str, Mapping[int, int]]
        ] = None,
    ) -> StageBaseline:
        family, stage, modality = key
        tau_star = _median_positive(self.tau, default=1.0)
        T_bar = {
            "pln": _median(self.T_pln, default=0.0),
            "per": _median(self.T_per, default=0.0),
            "coord": _median(self.T_coord, default=0.0),
            "nav": _median(self.T_nav, default=0.0),
            "man": _median(self.T_man, default=0.0),
            "redo": _median(self.T_redo, default=0.0),
        }
        delta_p_bar = _median_positive(self.dp_pos, default=1.0)
        delta_q_bar = _median_positive(self.dq_pos, default=1.0)
        r_bar = _median(self.risk, default=0.0)
        # W_rem_seg: nominal remaining stage-local work in SWE units.
        # Use the median *remaining steps* scaled by τ^* and divided by τ^*
        # (= median remaining steps) so it stays interpretable in SWE units.
        remaining_arr = np.asarray(self.remaining, dtype=np.float64)
        if remaining_arr.size == 0:
            w_rem = 1.0
            rem_median = 0.0
        else:
            rem_median = float(np.median(remaining_arr))
            w_rem = max(1.0, rem_median + 1.0)

        remaining_by_trajectory: Dict[str, List[float]] = defaultdict(list)
        for trajectory_id, remaining_work in zip(
            self.remaining_task_trajectory_ids,
            self.remaining_task,
        ):
            remaining_by_trajectory[str(trajectory_id)].append(float(remaining_work))
        trajectory_work_summary = {
            trajectory_id: float(np.median(np.asarray(values, dtype=np.float64)))
            for trajectory_id, values in remaining_by_trajectory.items()
            if values
        }
        if stage_remaining_work_by_trajectory is not None:
            trajectory_work_summary = {
                str(trajectory_id): float(value)
                for trajectory_id, value in stage_remaining_work_by_trajectory.items()
            }
        normalized_episode_stage_work = {
            str(episode_id): {
                int(stage_id): float(value)
                for stage_id, value in stage_values.items()
            }
            for episode_id, stage_values in (
                W_rem_star_by_episode_stage or {}
            ).items()
        }
        normalized_episode_stage_support = {
            str(episode_id): {
                int(stage_id): int(value)
                for stage_id, value in stage_values.items()
            }
            for episode_id, stage_values in (
                W_rem_support_by_episode_stage or {}
            ).items()
        }
        episode_stage_values = [
            float(stage_values[int(stage)])
            for stage_values in normalized_episode_stage_work.values()
            if int(stage) in stage_values
        ]
        if episode_stage_values:
            # Equal episode weighting is deliberate: reruns/seeds within one
            # episode first collapse to the episode x stage median.
            w_rem_star = max(
                1.0,
                float(np.median(np.asarray(episode_stage_values, dtype=np.float64))),
            )
        else:
            trajectory_work = list(trajectory_work_summary.values())
            remaining_task_arr = np.asarray(trajectory_work, dtype=np.float64)
            if remaining_task_arr.size == 0:
                w_rem_star = w_rem
            else:
                w_rem_star = max(1.0, float(np.median(remaining_task_arr)))

        # Per-dimension nominals
        def _median_pos(values: Iterable[float], default: float) -> float:
            arr = np.asarray([v for v in values if v is not None and v > 0], dtype=np.float64)
            return float(np.median(arr)) if arr.size > 0 else float(default)

        dt_plan_med = _median_pos(self.dt_plan, default=1.0)
        dt_sim_med = _median_pos(self.dt_sim, default=tau_star)
        dt_rt_med = _median_pos(self.dt_runtime, default=0.0)

        by_dim = {
            "plan": StageBaselineDim(
                tau_bar=max(1.0, dt_plan_med),
                W_rem_seg_bar=max(1.0, rem_median + 1.0),
            ),
            "sim": StageBaselineDim(
                tau_bar=max(1.0, dt_sim_med),
                W_rem_seg_bar=max(1.0, (rem_median + 1.0) * max(1.0, dt_sim_med)),
            ),
            "runtime": StageBaselineDim(
                tau_bar=max(dt_rt_med, 0.0),
                W_rem_seg_bar=max(dt_rt_med, 0.0) * max(1.0, rem_median + 1.0),
            ),
        }

        v_bar_channels = {
            "pln": _median(self.v_pln, default=0.0),
            "per": _median(self.v_per, default=0.0),
            "coord": _median(self.v_coord, default=0.0),
        }
        stability_n_samples = len(self.stability_vectors)
        if stability_n_samples:
            stability_array = np.asarray(self.stability_vectors, dtype=np.float64)
            stability_mean = np.mean(stability_array, axis=0)
            if stability_n_samples >= 2:
                stability_covariance = np.cov(
                    stability_array,
                    rowvar=False,
                    bias=True,
                )
            else:
                stability_covariance = np.zeros(
                    (stability_array.shape[1], stability_array.shape[1]),
                    dtype=np.float64,
                )
        else:
            stability_mean = np.asarray([], dtype=np.float64)
            stability_covariance = np.asarray([], dtype=np.float64)

        recovery_n_samples = min(
            len(self.v_pln),
            len(self.dt_plan),
            len(self.dp_neg),
            len(self.risk),
            len(self.cognitive_validity),
            len(self.raw_d_plan),
            len(self.raw_d_sim),
            len(self.has_wait),
        )
        recovery_mean: Dict[str, List[float]] = {}
        recovery_covariance: Dict[str, List[List[float]]] = {}
        recovery_covariance_rank: Dict[str, int] = {}
        recovery_covariance_condition: Dict[str, Optional[float]] = {}
        recovery_covariance_condition_reason: Dict[str, str] = {}
        recovery_covariance_shrinkage: Dict[str, Optional[float]] = {}
        recovery_covariance_scope: Dict[str, str] = {}
        recovery_covariance_source: Dict[str, Dict[str, Any]] = {}
        recovery_sufficient_statistics: Dict[str, Dict[str, Any]] = {}
        if recovery_n_samples:
            from habitat_llm.evaluation.metrics.rebound.recovery_features import (
                build_recovery_feature_groups,
            )

            grouped_rows: Dict[str, List[List[float]]] = {
                "cog": [],
                "phy": [],
                "debt": [],
            }
            for index in range(recovery_n_samples):
                validity = float(self.cognitive_validity[index])
                no_forward_progress = (
                    self.dp_pos[index] <= 1.0e-6
                    and self.dq_pos[index] <= 1.0e-6
                )
                idle_gap = (
                    max(
                        self.raw_d_plan[index] / max(float(dt_plan_med), 1.0e-12),
                        self.raw_d_sim[index] / max(float(dt_sim_med), 1.0e-12),
                    )
                    if self.has_wait[index] and no_forward_progress
                    else 0.0
                )
                groups = build_recovery_feature_groups(
                    volumes={
                        "pln": self.v_pln[index],
                        "per": self.v_per[index],
                        "coord": self.v_coord[index],
                    },
                    baseline_volumes=v_bar_channels,
                    validities={
                        "pln": validity,
                        "per": validity,
                        "coord": validity,
                    },
                    plan_work=self.raw_d_plan[index],
                    sim_work=self.raw_d_sim[index],
                    plan_baseline=dt_plan_med,
                    sim_baseline=dt_sim_med,
                    idle_gap=idle_gap,
                    redo_event=self.T_redo[index] > 0.0,
                    progress_debt=self.dp_neg[index],
                    goal_debt=self.dq_neg[index],
                    risk=self.risk[index],
                    progress_baseline=delta_p_bar,
                    goal_baseline=delta_q_bar,
                    risk_baseline=r_bar,
                )
                for group, values in groups.items():
                    grouped_rows[group].append(values)
            cog_array = np.asarray(grouped_rows["cog"], dtype=np.float64)
            phy_array = np.asarray(grouped_rows["phy"], dtype=np.float64)
            debt_array = np.asarray(grouped_rows["debt"], dtype=np.float64)

            for group, values in (
                ("cog", cog_array),
                ("phy", phy_array),
                ("debt", debt_array),
            ):
                stats = _recovery_sufficient_statistics(values)
                mean, covariance, shrinkage, rank, condition = (
                    _oas_from_sufficient_statistics(stats)
                )
                recovery_sufficient_statistics[group] = stats
                recovery_mean[group] = mean
                recovery_covariance[group] = covariance
                recovery_covariance_shrinkage[group] = shrinkage
                recovery_covariance_rank[group] = rank
                recovery_covariance_condition[group] = condition
                recovery_covariance_condition_reason[group] = (
                    "" if condition is not None else "rank_deficient_covariance"
                )
                recovery_covariance_scope[group] = "stage_exact"
                recovery_covariance_source[group] = {
                    "kind": "stage_exact",
                    "family": str(family),
                    "stage": int(stage),
                    "modality": str(modality),
                    "n_samples": int(stats["n_samples"]),
                    "n_trajectories": int(len(self.trajectory_ids)),
                }

        n_transitions = len(self.tau)
        n_trajectories = len(self.trajectory_ids)
        trajectory_provenance = _normalized_trajectory_provenance(
            stage_trajectory_provenance or self.trajectory_provenance
        )
        duplicate_episode_seed_trajectories = _duplicate_episode_seed_records(
            trajectory_provenance
        )
        formal_reasons: List[str] = []
        if int(stage) < 0:
            formal_reasons.append("terminal_or_unknown_stage")
        if n_trajectories < int(formal_min_trajectories):
            formal_reasons.append("insufficient_independent_trajectories")
        if n_transitions < int(formal_min_transitions):
            formal_reasons.append("insufficient_transitions")
        if set(self.trajectory_ids) - set(trajectory_provenance):
            formal_reasons.append("trajectory_provenance_missing")
        if set(self.trajectory_ids) - set(trajectory_work_summary):
            formal_reasons.append("remaining_work_trajectory_summary_missing")
        if not any(
            int(stage) in stage_values
            for stage_values in normalized_episode_stage_work.values()
        ):
            formal_reasons.append("episode_stage_remaining_work_missing")
        if duplicate_episode_seed_trajectories:
            formal_reasons.append("duplicate_episode_seed_trajectories")

        return StageBaseline(
            family=family,
            stage=stage,
            modality=modality,
            tau_star=tau_star,
            T_bar=T_bar,
            delta_p_bar=delta_p_bar,
            delta_q_bar=delta_q_bar,
            r_bar=r_bar,
            W_rem_seg_bar=w_rem,
            W_rem_star_swe=w_rem_star,
            by_dim=by_dim,
            v_bar_channels=v_bar_channels,
            stability_feature_names=list(STABILITY_FEATURE_NAMES),
            stability_mean=stability_mean.tolist(),
            stability_covariance=stability_covariance.tolist(),
            stability_n_samples=stability_n_samples,
            recovery_mean=recovery_mean,
            recovery_covariance=recovery_covariance,
            recovery_covariance_n_samples=recovery_n_samples,
            recovery_sufficient_statistics=recovery_sufficient_statistics,
            n_transitions=n_transitions,
            n_trajectories=n_trajectories,
            n_seeds=len(self.seed_ids),
            trajectory_ids=sorted(self.trajectory_ids),
            seed_ids=sorted(self.seed_ids),
            source_hashes=sorted(self.source_hashes),
            trajectory_provenance=trajectory_provenance,
            remaining_work_by_trajectory=trajectory_work_summary,
            W_rem_star_by_episode_stage=normalized_episode_stage_work,
            W_rem_support_by_episode_stage=normalized_episode_stage_support,
            duplicate_episode_seed_trajectories=(
                duplicate_episode_seed_trajectories
            ),
            recovery_covariance_rank=recovery_covariance_rank,
            recovery_covariance_condition=recovery_covariance_condition,
            recovery_covariance_condition_reason=recovery_covariance_condition_reason,
            recovery_covariance_shrinkage=recovery_covariance_shrinkage,
            recovery_covariance_scope=recovery_covariance_scope,
            recovery_covariance_source=recovery_covariance_source,
            formal_support_scope=(
                "exact_stage" if not formal_reasons else "diagnostic"
            ),
            formal_min_trajectories=int(formal_min_trajectories),
            formal_min_transitions=int(formal_min_transitions),
            formal_valid=not formal_reasons,
            formal_missing_reason=";".join(formal_reasons),
            n_samples=len(self.tau),
        )
