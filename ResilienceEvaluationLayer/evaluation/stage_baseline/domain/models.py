"""StageBaseline models."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional
from .stability_features import STABILITY_FEATURE_NAMES
from .constants import DEFAULT_FORMAL_MIN_TRAJECTORIES, DEFAULT_FORMAL_MIN_TRANSITIONS


logger = logging.getLogger(__name__)


@dataclass
class StageBaselineDim:
    """Per-dimension nominal values used by the multi-dim ``C_rec``.

    Each :class:`StageBaseline` carries three parallel :class:`StageBaselineDim`
    objects so that Plan-step / Sim-step / Runtime overheads can be
    compared against commensurate nominals without cross-unit mixing.

    * ``tau_bar`` — nominal per-step *work amount* in that dimension.  For
      Plan, this is typically 1 (one logical planning step per step).  For
      Sim, it is the median sim-step increment per planning step.  For
      Runtime, it is the median wall-clock elapsed per step (seconds).
    * ``W_rem_seg_bar`` — nominal stage-local remaining work in the same
      unit as ``tau_bar``.  For Plan, median number of remaining planning
      steps in the clean trajectory; for Sim, the corresponding remaining
      sim-steps; for Runtime, remaining seconds.
    """

    tau_bar: float = 1.0
    W_rem_seg_bar: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau_bar": float(self.tau_bar),
            "W_rem_seg_bar": float(self.W_rem_seg_bar),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StageBaselineDim":
        return cls(
            tau_bar=float(payload.get("tau_bar", 1.0)),
            W_rem_seg_bar=float(payload.get("W_rem_seg_bar", 1.0)),
        )


@dataclass
class StageBaseline:
    """Per-anchor baseline statistics.

    This is the stage-scoped specialization of the repository's resilience
    statistical-reference design. GE uses the same lifecycle at a fixed
    ``task_family`` scope instead of forcing family curves into a stage key.
    """

    family: str
    stage: int
    modality: str

    # Nominal step duration and work-time medians (all in the same time units)
    tau_star: float = 1.0
    T_bar: Dict[str, float] = field(default_factory=dict)

    # Positive deltas on progress / proposition fraction
    delta_p_bar: float = 1.0
    delta_q_bar: float = 1.0

    # Risk load median
    r_bar: float = 0.0

    # Nominal remaining stage-local work (in SWE units). Kept for backward
    # compatibility with callers that do not request a dimension-aware view;
    # semantically identical to ``by_dim['sim'].W_rem_seg_bar``.
    W_rem_seg_bar: float = 1.0

    # Nominal local continuation work from this disturbance anchor to clean
    # task-contract closure. This is the preferred denominator for formal
    # Rebound C_rec; the stage-local value above remains diagnostic.
    W_rem_star_swe: float = 1.0

    # Per-dimension nominals (plan / sim / runtime).
    by_dim: Dict[str, StageBaselineDim] = field(default_factory=dict)

    # Nominal channel volumes for the volume × validity cognitive work
    # model. Keys are ``cog_load_tracker.CHANNELS``.
    v_bar_channels: Dict[str, float] = field(default_factory=dict)

    # Appendix A.2 Stability normalization over
    # [Delta V, TD residual, GAE advantage, Delta p, Delta q, replan event].
    stability_feature_names: List[str] = field(
        default_factory=lambda: list(STABILITY_FEATURE_NAMES)
    )
    stability_mean: List[float] = field(default_factory=list)
    stability_covariance: List[List[float]] = field(default_factory=list)
    stability_n_samples: int = 0

    # Eq. (2) covariance for the normalized Rebound channel vectors.
    recovery_mean: Dict[str, List[float]] = field(default_factory=dict)
    recovery_covariance: Dict[str, List[List[float]]] = field(default_factory=dict)
    recovery_covariance_n_samples: int = 0
    # Exact additive moments for recomputing OAS after persistent merges.
    # Per group: {n_samples, sum, sum_outer}.
    recovery_sufficient_statistics: Dict[str, Dict[str, Any]] = field(
        default_factory=dict
    )

    # V3 anchor provenance and covariance diagnostics.  The explicit source
    # identities let persistent episode aggregates merge idempotently instead
    # of counting a rerun of the same export twice.
    n_transitions: int = 0
    n_trajectories: int = 0
    n_seeds: int = 0
    trajectory_ids: List[str] = field(default_factory=list)
    seed_ids: List[int] = field(default_factory=list)
    source_hashes: List[str] = field(default_factory=list)
    # Immutable identity of every clean trajectory contributing to this
    # episode-stage anchor.  The mapping is intentionally keyed by trajectory
    # id so persistent merges can distinguish a replay of the same export from
    # two different rollouts of the same (episode, seed) calibration cell.
    trajectory_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # One anchor-level clean-continuation summary per independent trajectory.
    remaining_work_by_trajectory: Dict[str, float] = field(default_factory=dict)
    # Formal W_rem* is estimated at episode x stage scope, independently of
    # the active modality.  JSON serialization uses string stage keys, while
    # the in-memory representation retains integer stages.
    W_rem_star_by_episode_stage: Dict[str, Dict[int, float]] = field(
        default_factory=dict
    )
    # Number of independent clean trajectories supporting each exact
    # episode x stage denominator.  Covariance support may be pooled at family
    # scope, but W_rem* is formal only when this exact cell meets the trajectory
    # threshold.
    W_rem_support_by_episode_stage: Dict[str, Dict[int, int]] = field(
        default_factory=dict
    )
    duplicate_episode_seed_trajectories: List[Dict[str, Any]] = field(
        default_factory=list
    )
    recovery_covariance_rank: Dict[str, int] = field(default_factory=dict)
    recovery_covariance_condition: Dict[str, Optional[float]] = field(
        default_factory=dict
    )
    recovery_covariance_condition_reason: Dict[str, str] = field(
        default_factory=dict
    )
    recovery_covariance_shrinkage: Dict[str, Optional[float]] = field(
        default_factory=dict
    )
    # Recovery covariance can either be supported by this exact stage or by
    # an explicitly enabled family x modality cross-stage pool.  Local
    # sufficient statistics remain local even when the runtime covariance is
    # borrowed, so later persistent merges can recompute the pool exactly.
    recovery_covariance_scope: Dict[str, str] = field(default_factory=dict)
    recovery_covariance_source: Dict[str, Dict[str, Any]] = field(
        default_factory=dict
    )
    formal_support_scope: str = "exact_stage"
    formal_min_trajectories: int = DEFAULT_FORMAL_MIN_TRAJECTORIES
    formal_min_transitions: int = DEFAULT_FORMAL_MIN_TRANSITIONS
    formal_valid: bool = True
    formal_missing_reason: str = ""
    # Machine-readable proof that a non-exact formal anchor is composed only
    # from compatible, sufficiently supported components.  Runtime consumers
    # must validate this payload before accepting
    # ``hierarchical_component_pool`` as formal evidence.
    formal_component_support: Dict[str, Dict[str, Any]] = field(
        default_factory=dict
    )

    # Bookkeeping
    n_samples: int = 0

    @property
    def baseline_scope(self) -> str:
        return "stage_anchor"

    @property
    def baseline_key(self) -> Dict[str, Any]:
        return {
            "task_family": self.family,
            "stage": int(self.stage),
            "modality": self.modality,
        }

    def dim(self, name: str) -> StageBaselineDim:
        if name in self.by_dim:
            return self.by_dim[name]
        # Fallbacks: sim defaults to the legacy W_rem_seg_bar;
        # plan/runtime default to unit values so they don't dominate C_rec.
        if name == "sim":
            dim = StageBaselineDim(tau_bar=max(1.0, self.tau_star), W_rem_seg_bar=self.W_rem_seg_bar)
        elif name == "plan":
            dim = StageBaselineDim(tau_bar=1.0, W_rem_seg_bar=max(1.0, self.W_rem_seg_bar))
        else:  # runtime
            dim = StageBaselineDim(tau_bar=max(1.0, self.tau_star), W_rem_seg_bar=max(1.0, self.W_rem_seg_bar))
        self.by_dim[name] = dim
        return dim

    def w_rem_star_for_episode_stage(
        self,
        episode_id: Any,
        stage: Optional[int] = None,
    ) -> Optional[float]:
        """Return the episode-scoped clean continuation denominator.

        ``None`` is returned when the artifact does not contain that exact
        episode-stage cell; callers can then preserve N/A semantics instead of
        silently falling back to the cross-episode diagnostic scalar.
        """

        episode_values = self.W_rem_star_by_episode_stage.get(str(episode_id))
        if not isinstance(episode_values, Mapping):
            return None
        resolved_stage = int(self.stage if stage is None else stage)
        value = episode_values.get(resolved_stage)
        if value is None:
            return None
        return float(value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_scope": self.baseline_scope,
            "baseline_key": self.baseline_key,
            "family": self.family,
            "stage": int(self.stage),
            "modality": self.modality,
            "tau_star": float(self.tau_star),
            "T_bar": {k: float(v) for k, v in self.T_bar.items()},
            "delta_p_bar": float(self.delta_p_bar),
            "delta_q_bar": float(self.delta_q_bar),
            "r_bar": float(self.r_bar),
            "W_rem_seg_bar": float(self.W_rem_seg_bar),
            "W_rem_star_swe": float(self.W_rem_star_swe),
            "by_dim": {k: v.to_dict() for k, v in self.by_dim.items()},
            "v_bar_channels": {k: float(v) for k, v in self.v_bar_channels.items()},
            "stability_feature_names": list(self.stability_feature_names),
            "stability_mean": [float(value) for value in self.stability_mean],
            "stability_covariance": [
                [float(value) for value in row]
                for row in self.stability_covariance
            ],
            "stability_n_samples": int(self.stability_n_samples),
            "recovery_covariance": {
                str(group): [
                    [float(value) for value in row]
                    for row in covariance
                ]
                for group, covariance in self.recovery_covariance.items()
            },
            "recovery_mean": {
                str(group): [float(value) for value in mean]
                for group, mean in self.recovery_mean.items()
            },
            "recovery_covariance_n_samples": int(
                self.recovery_covariance_n_samples
            ),
            "recovery_sufficient_statistics": {
                str(group): {
                    "n_samples": int(stats.get("n_samples", 0) or 0),
                    "sum": [float(value) for value in stats.get("sum", [])],
                    "sum_outer": [
                        [float(value) for value in row]
                        for row in stats.get("sum_outer", [])
                    ],
                }
                for group, stats in self.recovery_sufficient_statistics.items()
            },
            "n_transitions": int(self.n_transitions or self.n_samples),
            "n_trajectories": int(self.n_trajectories),
            "n_seeds": int(self.n_seeds),
            "trajectory_ids": sorted({str(value) for value in self.trajectory_ids}),
            "seed_ids": sorted({int(value) for value in self.seed_ids}),
            "source_hashes": sorted({str(value) for value in self.source_hashes}),
            "trajectory_provenance": {
                str(trajectory_id): {
                    "episode_id": str(provenance.get("episode_id", "")),
                    "seed": (
                        None
                        if provenance.get("seed") is None
                        else int(provenance["seed"])
                    ),
                    "source_hash": str(provenance.get("source_hash", "")),
                }
                for trajectory_id, provenance in sorted(
                    self.trajectory_provenance.items()
                )
                if isinstance(provenance, Mapping)
            },
            "remaining_work_by_trajectory": {
                str(trajectory_id): float(value)
                for trajectory_id, value in sorted(
                    self.remaining_work_by_trajectory.items()
                )
            },
            "W_rem_star_by_episode_stage": {
                str(episode_id): {
                    str(stage): float(value)
                    for stage, value in sorted(
                        stage_values.items(), key=lambda item: int(item[0])
                    )
                }
                for episode_id, stage_values in sorted(
                    self.W_rem_star_by_episode_stage.items()
                )
            },
            "W_rem_support_by_episode_stage": {
                str(episode_id): {
                    str(stage): int(value)
                    for stage, value in sorted(
                        stage_values.items(), key=lambda item: int(item[0])
                    )
                }
                for episode_id, stage_values in sorted(
                    self.W_rem_support_by_episode_stage.items()
                )
            },
            "duplicate_episode_seed_trajectories": [
                {
                    "episode_id": str(record.get("episode_id", "")),
                    "seed": int(record["seed"]),
                    "trajectory_ids": sorted(
                        str(value) for value in record.get("trajectory_ids", [])
                    ),
                }
                for record in self.duplicate_episode_seed_trajectories
                if record.get("seed") is not None
            ],
            "recovery_covariance_rank": {
                str(group): int(value)
                for group, value in self.recovery_covariance_rank.items()
            },
            "recovery_covariance_condition": {
                str(group): (None if value is None else float(value))
                for group, value in self.recovery_covariance_condition.items()
            },
            "recovery_covariance_condition_reason": {
                str(group): str(value)
                for group, value in self.recovery_covariance_condition_reason.items()
            },
            "recovery_covariance_shrinkage": {
                str(group): (None if value is None else float(value))
                for group, value in self.recovery_covariance_shrinkage.items()
            },
            "recovery_covariance_scope": {
                str(group): str(value)
                for group, value in self.recovery_covariance_scope.items()
            },
            "recovery_covariance_source": {
                str(group): dict(value)
                for group, value in self.recovery_covariance_source.items()
                if isinstance(value, Mapping)
            },
            "formal_support_scope": str(self.formal_support_scope),
            "formal_min_trajectories": int(self.formal_min_trajectories),
            "formal_min_transitions": int(self.formal_min_transitions),
            "formal_valid": bool(self.formal_valid),
            "formal_missing_reason": str(self.formal_missing_reason or ""),
            "formal_component_support": {
                str(component): dict(support)
                for component, support in self.formal_component_support.items()
                if isinstance(support, Mapping)
            },
            "n_samples": int(self.n_samples),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StageBaseline":
        raw_dims = payload.get("by_dim") or {}
        by_dim: Dict[str, StageBaselineDim] = {}
        if isinstance(raw_dims, Mapping):
            for key, sub in raw_dims.items():
                if isinstance(sub, Mapping):
                    by_dim[str(key)] = StageBaselineDim.from_dict(sub)
        channels_payload = payload.get("v_bar_channels") or {}
        v_bar_channels: Dict[str, float] = {}
        if isinstance(channels_payload, Mapping):
            for key, val in channels_payload.items():
                try:
                    v_bar_channels[str(key)] = float(val)
                except (TypeError, ValueError):
                    continue
        return cls(
            family=str(payload.get("family", "other")),
            stage=int(payload.get("stage", -1)),
            modality=str(payload.get("modality", "planning")),
            tau_star=float(payload.get("tau_star", 1.0)),
            T_bar={k: float(v) for k, v in (payload.get("T_bar") or {}).items()},
            delta_p_bar=float(payload.get("delta_p_bar", 1.0)),
            delta_q_bar=float(payload.get("delta_q_bar", 1.0)),
            r_bar=float(payload.get("r_bar", 0.0)),
            W_rem_seg_bar=float(payload.get("W_rem_seg_bar", 1.0)),
            W_rem_star_swe=float(
                payload.get(
                    "W_rem_star_swe",
                    payload.get("W_rem_seg_bar", 1.0),
                )
            ),
            by_dim=by_dim,
            v_bar_channels=v_bar_channels,
            stability_feature_names=[
                str(name)
                for name in payload.get(
                    "stability_feature_names", STABILITY_FEATURE_NAMES
                )
            ],
            stability_mean=[
                float(value) for value in payload.get("stability_mean", [])
            ],
            stability_covariance=[
                [float(value) for value in row]
                for row in payload.get("stability_covariance", [])
                if isinstance(row, (list, tuple))
            ],
            stability_n_samples=int(payload.get("stability_n_samples", 0)),
            recovery_covariance={
                str(group): [
                    [float(value) for value in row]
                    for row in covariance
                    if isinstance(row, (list, tuple))
                ]
                for group, covariance in (
                    payload.get("recovery_covariance", {}) or {}
                ).items()
                if isinstance(covariance, (list, tuple))
            },
            recovery_mean={
                str(group): [float(value) for value in mean]
                for group, mean in (
                    payload.get("recovery_mean", {}) or {}
                ).items()
                if isinstance(mean, (list, tuple))
            },
            recovery_covariance_n_samples=int(
                payload.get("recovery_covariance_n_samples", 0)
            ),
            recovery_sufficient_statistics={
                str(group): {
                    "n_samples": int(stats.get("n_samples", 0) or 0),
                    "sum": [float(value) for value in stats.get("sum", [])],
                    "sum_outer": [
                        [float(value) for value in row]
                        for row in stats.get("sum_outer", [])
                        if isinstance(row, (list, tuple))
                    ],
                }
                for group, stats in (
                    payload.get("recovery_sufficient_statistics", {}) or {}
                ).items()
                if isinstance(stats, Mapping)
            },
            n_transitions=int(
                payload.get("n_transitions", payload.get("n_samples", 0))
            ),
            n_trajectories=int(payload.get("n_trajectories", 0)),
            n_seeds=int(payload.get("n_seeds", 0)),
            trajectory_ids=[
                str(value) for value in payload.get("trajectory_ids", [])
            ],
            seed_ids=[int(value) for value in payload.get("seed_ids", [])],
            source_hashes=[
                str(value) for value in payload.get("source_hashes", [])
            ],
            trajectory_provenance={
                str(trajectory_id): {
                    "episode_id": str(provenance.get("episode_id", "")),
                    "seed": (
                        None
                        if provenance.get("seed") is None
                        else int(provenance["seed"])
                    ),
                    "source_hash": str(provenance.get("source_hash", "")),
                }
                for trajectory_id, provenance in (
                    payload.get("trajectory_provenance", {}) or {}
                ).items()
                if isinstance(provenance, Mapping)
            },
            remaining_work_by_trajectory={
                str(trajectory_id): float(value)
                for trajectory_id, value in (
                    payload.get("remaining_work_by_trajectory", {}) or {}
                ).items()
            },
            W_rem_star_by_episode_stage={
                str(episode_id): {
                    int(stage): float(value)
                    for stage, value in stage_values.items()
                }
                for episode_id, stage_values in (
                    payload.get("W_rem_star_by_episode_stage", {}) or {}
                ).items()
                if isinstance(stage_values, Mapping)
            },
            W_rem_support_by_episode_stage={
                str(episode_id): {
                    int(stage): int(value)
                    for stage, value in stage_values.items()
                }
                for episode_id, stage_values in (
                    payload.get("W_rem_support_by_episode_stage", {}) or {}
                ).items()
                if isinstance(stage_values, Mapping)
            },
            duplicate_episode_seed_trajectories=[
                {
                    "episode_id": str(record.get("episode_id", "")),
                    "seed": int(record["seed"]),
                    "trajectory_ids": sorted(
                        str(value) for value in record.get("trajectory_ids", [])
                    ),
                }
                for record in payload.get(
                    "duplicate_episode_seed_trajectories", []
                )
                if isinstance(record, Mapping) and record.get("seed") is not None
            ],
            recovery_covariance_rank={
                str(group): int(value)
                for group, value in (
                    payload.get("recovery_covariance_rank", {}) or {}
                ).items()
            },
            recovery_covariance_condition={
                str(group): (None if value is None else float(value))
                for group, value in (
                    payload.get("recovery_covariance_condition", {}) or {}
                ).items()
            },
            recovery_covariance_condition_reason={
                str(group): str(value)
                for group, value in (
                    payload.get("recovery_covariance_condition_reason", {}) or {}
                ).items()
            },
            recovery_covariance_shrinkage={
                str(group): (None if value is None else float(value))
                for group, value in (
                    payload.get("recovery_covariance_shrinkage", {}) or {}
                ).items()
            },
            recovery_covariance_scope={
                str(group): str(value)
                for group, value in (
                    payload.get("recovery_covariance_scope", {}) or {}
                ).items()
            },
            recovery_covariance_source={
                str(group): dict(value)
                for group, value in (
                    payload.get("recovery_covariance_source", {}) or {}
                ).items()
                if isinstance(value, Mapping)
            },
            formal_support_scope=str(
                payload.get("formal_support_scope", "exact_stage")
            ),
            formal_min_trajectories=int(
                payload.get(
                    "formal_min_trajectories",
                    DEFAULT_FORMAL_MIN_TRAJECTORIES,
                )
            ),
            formal_min_transitions=int(
                payload.get(
                    "formal_min_transitions",
                    DEFAULT_FORMAL_MIN_TRANSITIONS,
                )
            ),
            formal_valid=bool(payload.get("formal_valid", True)),
            formal_missing_reason=str(payload.get("formal_missing_reason", "") or ""),
            formal_component_support={
                str(component): dict(support)
                for component, support in (
                    payload.get("formal_component_support", {}) or {}
                ).items()
                if isinstance(support, Mapping)
            },
            n_samples=int(payload.get("n_samples", 0)),
        )
