#!/usr/bin/env python3

r"""
Stage Baseline Estimator (offline)
==================================

Implements the *clean-pass* baseline estimator described in §1.2 of the
resilience design doc. Reads manifest-bearing critic JSON exports produced
during clean (unperturbed) evaluation runs and produces a ``stage_baseline.json``
with per-anchor nominal values:

* ``tau_star``      (:math:`\tau^*(a)`): median step duration
* ``T_bar_<mod>``   (:math:`\bar T^x(a)`): median per-step cognitive/physical
  work time for each modality ``x`` in
  ``{pln, per, coord, nav, man, redo}``
* ``delta_p_bar``   (:math:`\bar{\Delta p}(a)`): median positive delta of
  ``task_percent_complete``
* ``delta_q_bar``   (:math:`\bar{\Delta q}(a)`): median positive delta of
  ``proposition_satisfied_fraction``
* ``r_bar``         (:math:`\bar r(a)`): median normalized risk load
* ``W_rem_seg_bar`` (:math:`W_{rem}^{*,seg}(a)`): nominal stage-local remaining
  work (in SWE units), computed from the number of steps still required to
  close the current stage in the clean trajectory.

The class is intentionally standalone: it only depends on the lightweight
:class:`StageResolver` and standard library + ``numpy``. It is meant to be
run as a one-shot offline script after every clean baseline sweep.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from habitat_llm.evaluation.recording.reader import (load_full_stability_export)

from ..domain.anchors import StageAnchor, StageResolver
from ..domain.stability_features import (
    STABILITY_FEATURE_NAMES,
    extract_stability_vector,
)
from ..domain.constants import (
    STAGE_BASELINE_ESTIMATOR_VERSION,
    RECOVERY_FEATURE_VERSION,
    DEFAULT_FORMAL_MIN_TRAJECTORIES,
    DEFAULT_FORMAL_MIN_TRANSITIONS,
    STABILITY_POOL_MODALITY,
    RECOVERY_POOL_MODALITY,
    RESERVED_POOL_MODALITIES,
    BASELINE_DIMENSIONS,
)
from ..domain.models import StageBaseline, StageBaselineDim
from .statistics import (
    _median_positive,
    _normalized_trajectory_provenance,
    _duplicate_episode_seed_records,
    _oas_from_sufficient_statistics,
)
from .accumulator import _Accumulator
from ..domain.trajectory_validation import _get_info, _clean_outcome_status
from ..storage import artifact_io


logger = logging.getLogger(__name__)


def _group_by_episode(records: Iterable[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    records = list(records)
    if any(record.get("state_kind") == "state" for record in records):
        records = [record for record in records if record.get("state_kind") == "state"]
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        ep_id = str(rec.get("episode_id", rec.get("episode_filename", "unknown")))
        groups[ep_id].append(dict(rec))
    for ep_id in list(groups.keys()):
        groups[ep_id].sort(
            key=lambda r: (
                int(r.get("transition_index", r.get("loop_step_count", r.get("step_count", 0))) or 0)
            )
        )
    return groups


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cognitive_event_keys(record: Mapping[str, Any]) -> Dict[str, set[str]]:
    """Extract active event identities for clean/runtime edge-count parity."""

    from habitat_llm.evaluation.metrics.rebound.recovery_features import (
        cognitive_event_keys,
    )

    info = _get_info(record)
    merged = dict(record)
    merged.update(info)
    return cognitive_event_keys(merged)


def _has_wait_action(record: Mapping[str, Any]) -> bool:
    """Detect the same observable Wait forms consumed by runtime features."""

    from habitat_llm.evaluation.metrics.rebound.recovery_features import (
        normalized_action_name,
    )

    info = _get_info(record)
    merged = dict(record)
    merged.update(info)
    actions = merged.get("high_level_actions") or {}
    if isinstance(actions, Mapping) and any(
        normalized_action_name(action) == "wait" for action in actions.values()
    ):
        return True
    recent_action = merged.get("recent_action")
    if recent_action not in (None, ""):
        return any(
            normalized_action_name(action) == "wait"
            for action in str(recent_action).split(";")
        )
    return False


@dataclass
class _StepDerivatives:
    """Per-step derived quantities used during baseline accumulation."""

    anchor: StageAnchor
    dt_sim: float
    d_plan: float
    d_sim: float
    dt_runtime: float
    dp: float
    dq: float
    r: float
    replan_event: bool
    response_event: bool
    redo_event: bool
    has_wait: bool
    remaining_stage_steps: int
    remaining_task_steps: int
    remaining_task_work: float = 0.0
    v_pln: float = 0.0
    v_per: float = 0.0
    v_coord: float = 0.0
    cognitive_validity: float = 1.0
    stability_vector: Optional[List[float]] = None


class StageBaselineEstimator:
    """Estimate per-anchor baselines from clean critic exports."""

    def __init__(
        self,
        tau_pln: float = 0.1,
        tau_per: float = 0.1,
        tau_coord: float = 0.1,
        resolver: Optional[StageResolver] = None,
        formal_min_trajectories: int = DEFAULT_FORMAL_MIN_TRAJECTORIES,
        formal_min_transitions: int = DEFAULT_FORMAL_MIN_TRANSITIONS,
        require_successful_clean: bool = False,
        cognitive_lookahead: int = 5,
        allow_family_covariance_shrinkage: bool = False,
    ) -> None:
        # Per-event nominal service times for cognitive work (seconds). These
        # are overridden by the ``resilience_config.yaml``; MVP defaults are
        # conservative and unit-consistent so C_rec stays dimensionless.
        self.tau_pln = float(tau_pln)
        self.tau_per = float(tau_per)
        self.tau_coord = float(tau_coord)
        self.resolver = resolver or StageResolver()
        self.formal_min_trajectories = max(1, int(formal_min_trajectories))
        self.formal_min_transitions = max(1, int(formal_min_transitions))
        self.require_successful_clean = bool(require_successful_clean)
        self.cognitive_lookahead = max(1, int(cognitive_lookahead))
        self.allow_family_covariance_shrinkage = bool(
            allow_family_covariance_shrinkage
        )

    # ------------------------------------------------------------------
    # Core derivation
    # ------------------------------------------------------------------
    def _derive_step(
        self,
        prev: Mapping[str, Any],
        curr: Mapping[str, Any],
        episode: Any,
        family_override: Optional[str],
    ) -> _StepDerivatives:
        info_prev = _get_info(prev)
        info_curr = _get_info(curr)
        anchor = self.resolver.resolve(info_curr, episode=episode, family_override=family_override)

        # Elapsed sim/planning steps along the trajectory
        prev_sim = float(info_prev.get("sim_step_count", 0) or 0)
        curr_sim = float(info_curr.get("sim_step_count", prev_sim) or prev_sim)
        prev_plan = float(info_prev.get("planning_step_count", 0) or 0)
        curr_plan = float(info_curr.get("planning_step_count", prev_plan) or prev_plan)

        d_sim = max(0.0, curr_sim - prev_sim)
        d_plan = max(0.0, curr_plan - prev_plan)

        # Use sim-step delta as a proxy for step duration τ when wall-clock
        # timings are missing. With a unit scaling this preserves the
        # dimensional analysis of C_rec (SWE-per-step).
        dt_sim = d_sim if d_sim > 0 else 1.0

        # Progress / proposition deltas
        dp = float(info_curr.get("task_percent_complete", 0.0) or 0.0) - float(
            info_prev.get("task_percent_complete", 0.0) or 0.0
        )
        prev_stage = self.resolver.current_stage(info_prev)
        q_prev = self.resolver.stage_progress(info_prev, prev_stage)
        q_curr = self.resolver.stage_progress(info_curr, anchor.stage)
        dq = float(q_curr) - float(q_prev)

        # Risk load (normalized CBF / collision count). Best effort extraction.
        r = float(
            info_curr.get(
                "cbf_penalty_step",
                info_curr.get("cbf_penalty", info_curr.get("safety_penalty", 0.0)),
            )
            or 0.0
        )

        # Runtime (wall clock) — optional; clean exports may not carry it.
        prev_rt = float(info_prev.get("runtime_elapsed", prev.get("runtime_elapsed", 0.0)) or 0.0)
        curr_rt = float(info_curr.get("runtime_elapsed", curr.get("runtime_elapsed", prev_rt)) or prev_rt)
        dt_runtime = max(0.0, curr_rt - prev_rt) if curr_rt >= prev_rt else 0.0

        # Event-like flags from analysis_tags (written by A2CCritic)
        tags = info_curr.get("analysis_tags") or curr.get("analysis_tags") or []
        if isinstance(tags, str):
            tags = [tags]
        tag_set = {str(t) for t in tags}
        previous_events = _cognitive_event_keys(prev)
        current_events = _cognitive_event_keys(curr)
        new_events = {
            channel: current_events[channel] - previous_events[channel]
            for channel in ("pln", "per", "coord")
        }
        replan_event = bool(new_events["pln"])
        response_event = bool(new_events["per"])
        redo_event = bool(tag_set & {"retry_event", "backtrack_event"})

        # Cognitive volumes (counts per step) used by the volume × validity
        # model. Sources mirror :class:`CogLoadTracker.observe_step`.
        v_pln = float(len(new_events["pln"]))
        v_per = float(len(new_events["per"]))
        v_coord = float(len(new_events["coord"]))
        stability_vector_arr = extract_stability_vector(
            prev,
            curr,
            planning_event=replan_event,
        )
        stability_vector = (
            stability_vector_arr.tolist()
            if stability_vector_arr is not None
            else None
        )

        return _StepDerivatives(
            anchor=anchor,
            dt_sim=dt_sim,
            d_plan=d_plan,
            d_sim=d_sim,
            dt_runtime=dt_runtime,
            dp=dp,
            dq=dq,
            r=r,
            replan_event=replan_event,
            response_event=response_event,
            redo_event=redo_event,
            has_wait=_has_wait_action(curr),
            remaining_stage_steps=0,
            remaining_task_steps=0,
            v_pln=v_pln,
            v_per=v_per,
            v_coord=v_coord,
            stability_vector=stability_vector,
        )

    # ------------------------------------------------------------------
    # Stage-local remaining work computation
    # ------------------------------------------------------------------
    @staticmethod
    def _annotate_remaining_stage_steps(steps: List[_StepDerivatives]) -> None:
        """Fill ``remaining_stage_steps`` by scanning each stage run backward."""
        if not steps:
            return
        n = len(steps)
        run_end: Dict[int, int] = {}
        # Build end index (exclusive) of each contiguous stage run
        start = 0
        for i in range(1, n + 1):
            if i == n or steps[i].anchor.stage != steps[start].anchor.stage:
                for j in range(start, i):
                    run_end[j] = i
                start = i
        for i, step in enumerate(steps):
            end = run_end.get(i, i + 1)
            step.remaining_stage_steps = max(0, end - i - 1)

    @staticmethod
    def _pooled_tau_by_anchor(
        trajectories: Iterable[Sequence[_StepDerivatives]],
    ) -> Dict[Tuple[str, int, str], float]:
        grouped: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
        for steps in trajectories:
            for step in steps:
                grouped[step.anchor.key()].append(max(float(step.d_sim), 1.0))
        return {
            key: _median_positive(values, default=1.0)
            for key, values in grouped.items()
        }

    @staticmethod
    def _annotate_remaining_task_steps(
        steps: List[_StepDerivatives],
        tau_by_anchor: Optional[Mapping[Tuple[str, int, str], float]] = None,
    ) -> None:
        """Fill standardized clean-continuation work to task closure.

        Grouped calibration supplies one pooled ``tau_by_anchor`` estimated
        from every accepted clean trajectory.  The optional local fallback is
        retained only for the single-trajectory public API.
        """

        if tau_by_anchor is None:
            tau_by_anchor = StageBaselineEstimator._pooled_tau_by_anchor([steps])

        running_work = 0.0
        for reverse_index, step in enumerate(reversed(steps)):
            tau_star = max(tau_by_anchor.get(step.anchor.key(), 1.0), 1.0e-12)
            running_work += max(float(step.d_sim), 1.0) / tau_star
            step.remaining_task_work = float(running_work)
            step.remaining_task_steps = int(reverse_index)

    def _prepare_episode_steps(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        episode: Any = None,
        family_override: Optional[str] = None,
    ) -> Tuple[List[Mapping[str, Any]], List[_StepDerivatives]]:
        filtered_records = list(records)
        if any(record.get("state_kind") == "state" for record in filtered_records):
            filtered_records = [
                record
                for record in filtered_records
                if record.get("state_kind") == "state"
            ]
        if len(filtered_records) < 2:
            return filtered_records, []
        steps = [
            self._derive_step(prev, curr, episode, family_override)
            for prev, curr in zip(filtered_records[:-1], filtered_records[1:])
        ]
        self._annotate_remaining_stage_steps(steps)
        self._annotate_cognitive_validity(steps)
        return filtered_records, steps

    @staticmethod
    def _trajectory_stage_remaining_work(
        steps: Sequence[_StepDerivatives],
    ) -> Dict[Tuple[str, int], float]:
        values: Dict[Tuple[str, int], List[float]] = defaultdict(list)
        for step in steps:
            values[(step.anchor.family, int(step.anchor.stage))].append(
                float(step.remaining_task_work)
            )
        return {
            key: float(np.median(np.asarray(stage_values, dtype=np.float64)))
            for key, stage_values in values.items()
            if stage_values
        }

    def _accumulate_prepared_steps(
        self,
        steps: Sequence[_StepDerivatives],
        *,
        trajectory_id: str,
        episode_id: str,
        seed: Optional[int],
        source_hash: Optional[str],
    ) -> Dict[Tuple[str, int, str], "_Accumulator"]:
        accumulators: Dict[Tuple[str, int, str], _Accumulator] = defaultdict(
            _Accumulator
        )
        for step in steps:
            key = step.anchor.key()
            accumulators[key].add(
                step,
                self,
                trajectory_id=trajectory_id,
                episode_id=episode_id,
                seed=seed,
                source_hash=source_hash,
            )
        return accumulators

    def _annotate_cognitive_validity(self, steps: List[_StepDerivatives]) -> None:
        for index, step in enumerate(steps):
            future = steps[index + 1 : index + 1 + self.cognitive_lookahead]
            if not future:
                step.cognitive_validity = 0.0
                continue
            productive = sum(
                1 for item in future if item.dp > 1.0e-6 or item.dq > 1.0e-6
            )
            step.cognitive_validity = float(productive) / float(len(future))

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def estimate_from_episode(
        self,
        records: Sequence[Mapping[str, Any]],
        episode: Any = None,
        family_override: Optional[str] = None,
        trajectory_id: Optional[str] = None,
        seed: Optional[int] = None,
        source_hash: Optional[str] = None,
    ) -> Dict[Tuple[str, int, str], "_Accumulator"]:
        """Accumulate per-anchor samples from a single episode trajectory."""
        filtered_records, steps = self._prepare_episode_steps(
            records,
            episode=episode,
            family_override=family_override,
        )
        if not steps:
            return {}
        self._annotate_remaining_task_steps(steps)
        episode_id = str(
            filtered_records[0].get(
                "episode_id",
                filtered_records[0].get("episode_filename", "unknown"),
            )
        )
        if trajectory_id is None:
            trajectory_id = f"episode:{episode_id}"
        return self._accumulate_prepared_steps(
            steps,
            trajectory_id=str(trajectory_id),
            episode_id=episode_id,
            seed=seed,
            source_hash=source_hash,
        )

    def estimate_from_exports(
        self,
        export_paths: Sequence[Path],
        family_override: Optional[str] = None,
    ) -> Dict[Tuple[str, int, str], StageBaseline]:
        """Read critic export files and produce ``(f, ℓ, m) -> StageBaseline``."""
        baselines, _by_episode, _stats = self.estimate_grouped_from_exports(
            export_paths,
            family_override=family_override,
        )
        return baselines

    def estimate_grouped_from_exports(
        self,
        export_paths: Sequence[Path],
        family_override: Optional[str] = None,
        source_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Tuple[
        Dict[Tuple[str, int, str], StageBaseline],
        Dict[str, Dict[Tuple[str, int, str], StageBaseline]],
        Dict[str, Any],
    ]:
        """Estimate global and per-episode baselines in one export scan.

        The global hash baseline remains the precise run-specific artifact.
        The per-episode output maintains a coarser persistent cache that can be
        reused when a matching hash baseline is unavailable.
        """
        combined: Dict[Tuple[str, int, str], _Accumulator] = defaultdict(_Accumulator)
        by_episode: Dict[str, Dict[Tuple[str, int, str], _Accumulator]] = defaultdict(
            lambda: defaultdict(_Accumulator)
        )
        prepared_trajectories: List[Dict[str, Any]] = []
        episode_export_counts: Dict[str, int] = defaultdict(int)
        episode_record_counts: Dict[str, int] = defaultdict(int)
        total_records = 0
        accepted_export_count = 0
        skipped_export_reasons: Counter[str] = Counter()
        skipped_exports: List[Dict[str, str]] = []
        source_hashes: List[str] = []
        duplicate_source_hashes: List[str] = []
        seen_source_hashes: set[str] = set()
        accepted_episode_ids: set[str] = set()
        succeeded_trajectories: List[Dict[str, Any]] = []
        excluded_trajectories: List[Dict[str, Any]] = []
        for path in export_paths:
            path = Path(path)
            resolved_key = str(path.resolve())
            provenance = dict(
                (source_metadata or {}).get(
                    resolved_key,
                    (source_metadata or {}).get(str(path), {}),
                )
                or {}
            )
            try:
                source_hash = str(provenance.get("source_hash") or _sha256_file(path))
            except OSError as exc:
                reason = f"critic_export_unreadable:{type(exc).__name__}"
                skipped_export_reasons[reason] += 1
                skipped_exports.append({"path": str(path), "reason": reason})
                continue
            if source_hash in seen_source_hashes:
                duplicate_source_hashes.append(source_hash)
                skipped_export_reasons["duplicate_source_hash"] += 1
                skipped_exports.append(
                    {"path": str(path), "reason": "duplicate_source_hash"}
                )
                continue
            seen_source_hashes.add(source_hash)
            source_hashes.append(source_hash)
            raw_seed = provenance.get("seed")
            try:
                seed = int(raw_seed) if raw_seed is not None else None
            except (TypeError, ValueError):
                seed = None
            export = load_full_stability_export(Path(path))
            if not export.valid:
                reason = export.missing_reason or "critic_export_contract_invalid"
                skipped_export_reasons[reason] += 1
                skipped_exports.append({"path": str(path), "reason": reason})
                logger.warning("Skipping invalid critic export %s: %s", path, reason)
                continue
            records = list(export.records)
            total_records += len(records)
            export_used = False
            for ep_id, ep_records in _group_by_episode(records).items():
                if len(ep_records) < 2:
                    continue
                ep_key = str(ep_id)
                outcome_valid, outcome_reason = _clean_outcome_status(ep_records)
                if self.require_successful_clean and not outcome_valid:
                    excluded_trajectories.append(
                        {
                            "episode_id": ep_key,
                            "seed": seed,
                            "source_hash": source_hash,
                            "path": str(path),
                            "reason": outcome_reason,
                        }
                    )
                    continue
                trajectory_id = f"sha256:{source_hash}:episode:{ep_key}"
                filtered_records, steps = self._prepare_episode_steps(
                    ep_records,
                    family_override=family_override,
                )
                if not steps:
                    continue
                prepared_trajectories.append(
                    {
                        "episode_id": ep_key,
                        "records": filtered_records,
                        "steps": steps,
                        "trajectory_id": trajectory_id,
                        "seed": seed,
                        "source_hash": source_hash,
                    }
                )
                export_used = True
                accepted_episode_ids.add(ep_key)
                episode_export_counts[ep_key] += 1
                episode_record_counts[ep_key] += len(filtered_records)
                succeeded_trajectories.append(
                    {
                        "episode_id": ep_key,
                        "seed": seed,
                        "source_hash": source_hash,
                        "path": str(path),
                        "trajectory_id": trajectory_id,
                    }
                )
            if export_used:
                accepted_export_count += 1
            else:
                reason = "critic_export_no_usable_episode_trajectory"
                skipped_export_reasons[reason] += 1
                skipped_exports.append({"path": str(path), "reason": reason})

        # Formal W_rem* is a two-pass estimator.  First estimate one shared
        # nominal tau*(a) from every accepted clean trajectory; only then may
        # any individual trajectory be integrated to task closure.
        pooled_tau_by_anchor = self._pooled_tau_by_anchor(
            trajectory["steps"] for trajectory in prepared_trajectories
        )
        stage_remaining_work: Dict[
            Tuple[str, int], Dict[str, float]
        ] = defaultdict(dict)
        stage_trajectory_provenance: Dict[
            Tuple[str, int], Dict[str, Dict[str, Any]]
        ] = defaultdict(dict)
        episode_stage_work_samples: Dict[
            Tuple[str, int, str], List[float]
        ] = defaultdict(list)

        for trajectory in prepared_trajectories:
            steps = trajectory["steps"]
            trajectory_id = str(trajectory["trajectory_id"])
            episode_id = str(trajectory["episode_id"])
            seed = trajectory.get("seed")
            source_hash = str(trajectory.get("source_hash") or "")
            self._annotate_remaining_task_steps(steps, pooled_tau_by_anchor)
            acc = self._accumulate_prepared_steps(
                steps,
                trajectory_id=trajectory_id,
                episode_id=episode_id,
                seed=seed,
                source_hash=source_hash,
            )
            for key, sub in acc.items():
                combined[key].merge(sub)
                by_episode[episode_id][key].merge(sub)

            provenance_record = {
                "episode_id": episode_id,
                "seed": int(seed) if seed is not None else None,
                "source_hash": source_hash,
            }
            for (family, stage), remaining_work in (
                self._trajectory_stage_remaining_work(steps).items()
            ):
                stage_key = (str(family), int(stage))
                stage_remaining_work[stage_key][trajectory_id] = float(
                    remaining_work
                )
                stage_trajectory_provenance[stage_key][trajectory_id] = dict(
                    provenance_record
                )
                episode_stage_work_samples[
                    (str(family), int(stage), episode_id)
                ].append(float(remaining_work))

        episode_stage_work: Dict[
            Tuple[str, int], Dict[str, Dict[int, float]]
        ] = defaultdict(dict)
        episode_stage_support: Dict[
            Tuple[str, int], Dict[str, Dict[int, int]]
        ] = defaultdict(dict)
        for (family, stage, episode_id), values in episode_stage_work_samples.items():
            episode_stage_work[(family, stage)][episode_id] = {
                int(stage): float(np.median(np.asarray(values, dtype=np.float64)))
            }
            episode_stage_support[(family, stage)][episode_id] = {
                int(stage): int(len(values))
            }

        def _finalize(
            key: Tuple[str, int, str],
            acc: _Accumulator,
            *,
            episode_id: Optional[str] = None,
        ) -> StageBaseline:
            family, stage, _modality = key
            stage_key = (str(family), int(stage))
            provenance = stage_trajectory_provenance.get(stage_key, {})
            remaining_work = stage_remaining_work.get(stage_key, {})
            work_by_episode = episode_stage_work.get(stage_key, {})
            support_by_episode = episode_stage_support.get(stage_key, {})
            if episode_id is not None:
                provenance = {
                    trajectory_id: record
                    for trajectory_id, record in provenance.items()
                    if str(record.get("episode_id", "")) == str(episode_id)
                }
                remaining_work = {
                    trajectory_id: value
                    for trajectory_id, value in remaining_work.items()
                    if trajectory_id in provenance
                }
                work_by_episode = {
                    str(episode_id): dict(work_by_episode[str(episode_id)])
                } if str(episode_id) in work_by_episode else {}
                support_by_episode = {
                    str(episode_id): dict(support_by_episode[str(episode_id)])
                } if str(episode_id) in support_by_episode else {}
            return acc.finalize(
                key,
                formal_min_trajectories=self.formal_min_trajectories,
                formal_min_transitions=self.formal_min_transitions,
                stage_remaining_work_by_trajectory=remaining_work,
                stage_trajectory_provenance=provenance,
                W_rem_star_by_episode_stage=work_by_episode,
                W_rem_support_by_episode_stage=support_by_episode,
            )

        logger.info(
            "StageBaselineEstimator processed %d critic records across %d/%d files",
            total_records,
            accepted_export_count,
            len(export_paths),
        )
        combined_baselines = {
            key: _finalize(key, acc)
            for key, acc in combined.items()
        }
        episode_baselines = {
            ep_id: {
                key: _finalize(key, acc, episode_id=ep_id)
                for key, acc in accs.items()
            }
            for ep_id, accs in by_episode.items()
        }
        hierarchical_component_promotions = self._materialize_hierarchical_baselines(
            combined_baselines,
            combined,
            _finalize,
        )
        for episode_id, episode_map in episode_baselines.items():
            hierarchical_component_promotions += (
                self._materialize_hierarchical_baselines(
                    episode_map,
                    by_episode[episode_id],
                    lambda key, acc, episode_id=episode_id: _finalize(
                        key,
                        acc,
                        episode_id=episode_id,
                    ),
                )
            )
        family_covariance_shrinkage_applied = 0
        if self.allow_family_covariance_shrinkage:
            family_pools = self._build_family_covariance_pools(combined_baselines)
            family_covariance_shrinkage_applied += (
                self._apply_family_covariance_shrinkage(
                    combined_baselines,
                    family_pools,
                )
            )
            for episode_map in episode_baselines.values():
                family_covariance_shrinkage_applied += (
                    self._apply_family_covariance_shrinkage(
                        episode_map,
                        family_pools,
                    )
                )
        stats = {
            "total_records": int(total_records),
            "export_file_count": int(len(export_paths)),
            "accepted_export_file_count": int(accepted_export_count),
            "skipped_export_file_count": int(
                len(export_paths) - accepted_export_count
            ),
            "skipped_export_reasons": dict(skipped_export_reasons),
            "skipped_exports": skipped_exports,
            # Explicit aliases make the fail-closed status self-describing in
            # persisted estimator metadata and downstream diagnostics.
            "invalid_export_file_count": int(
                len(export_paths) - accepted_export_count
            ),
            "invalid_export_reasons": dict(skipped_export_reasons),
            "invalid_exports": skipped_exports,
            "episode_export_counts": dict(episode_export_counts),
            "episode_record_counts": dict(episode_record_counts),
            "accepted_episode_ids": sorted(accepted_episode_ids),
            "succeeded_trajectories": succeeded_trajectories,
            "excluded_trajectories": excluded_trajectories,
            "source_hashes": sorted(source_hashes),
            "duplicate_source_hashes": sorted(set(duplicate_source_hashes)),
            "pooled_tau_by_anchor": [
                {
                    "family": family,
                    "stage": int(stage),
                    "modality": modality,
                    "tau_star": float(value),
                }
                for (family, stage, modality), value in sorted(
                    pooled_tau_by_anchor.items()
                )
            ],
            "duplicate_episode_seed_trajectories": (
                _duplicate_episode_seed_records(
                    {
                        str(trajectory["trajectory_id"]): {
                            "episode_id": str(trajectory["episode_id"]),
                            "seed": trajectory.get("seed"),
                            "source_hash": str(
                                trajectory.get("source_hash") or ""
                            ),
                        }
                        for trajectory in prepared_trajectories
                    }
                )
            ),
            "family_covariance_shrinkage_enabled": bool(
                self.allow_family_covariance_shrinkage
            ),
            "family_covariance_shrinkage_applied_anchor_count": int(
                family_covariance_shrinkage_applied
            ),
            "hierarchical_component_promoted_anchor_count": int(
                hierarchical_component_promotions
            ),
            "stability_pool_modality": STABILITY_POOL_MODALITY,
            "recovery_pool_modality": RECOVERY_POOL_MODALITY,
            "feature_version": RECOVERY_FEATURE_VERSION,
            "estimator_version": STAGE_BASELINE_ESTIMATOR_VERSION,
        }
        return combined_baselines, episode_baselines, stats

    @staticmethod
    def _build_stage_pool_accumulators(
        accumulators: Mapping[Tuple[str, int, str], "_Accumulator"],
    ) -> Dict[Tuple[str, int], "_Accumulator"]:
        """Pool every observed action modality within each family x stage.

        Each transition belongs to exactly one exact modality accumulator, so
        merging the exact accumulators neither duplicates nor drops records.
        The reserved component pools are materialized only after this merge.
        """

        pools: Dict[Tuple[str, int], _Accumulator] = defaultdict(_Accumulator)
        for (family, stage, modality), accumulator in accumulators.items():
            if str(modality) in RESERVED_POOL_MODALITIES:
                continue
            pools[(str(family), int(stage))].merge(accumulator)
        return dict(pools)

    @staticmethod
    def _remaining_work_component_support(
        baseline: StageBaseline,
    ) -> Dict[str, Any]:
        cells: List[Dict[str, Any]] = []
        for episode_id, stage_values in sorted(
            baseline.W_rem_star_by_episode_stage.items()
        ):
            if int(baseline.stage) not in stage_values:
                continue
            support_values = baseline.W_rem_support_by_episode_stage.get(
                str(episode_id), {}
            )
            support = int(support_values.get(int(baseline.stage), 0) or 0)
            cells.append(
                {
                    "episode_id": str(episode_id),
                    "stage": int(baseline.stage),
                    "n_trajectories": support,
                    "valid": support >= int(baseline.formal_min_trajectories),
                }
            )
        valid_episode_ids = [
            str(cell["episode_id"]) for cell in cells if bool(cell["valid"])
        ]
        invalid_episode_ids = [
            str(cell["episode_id"]) for cell in cells if not bool(cell["valid"])
        ]
        return {
            "scope": "episode_stage_exact",
            # Artifact-level component support means at least one episode can
            # be evaluated formally.  Runtime remains episode-strict through
            # w_rem_star_for_episode_stage(), which rejects every under-
            # supported cell independently.
            "valid": bool(valid_episode_ids),
            "min_trajectories": int(baseline.formal_min_trajectories),
            "valid_episode_ids": valid_episode_ids,
            "invalid_episode_ids": invalid_episode_ids,
            "cells": cells,
        }

    @staticmethod
    def _recovery_normalizer_payload(
        baseline: StageBaseline,
    ) -> Dict[str, Any]:
        return {
            "v_bar_channels": {
                str(name): float(value)
                for name, value in baseline.v_bar_channels.items()
            },
            "delta_p_bar": float(baseline.delta_p_bar),
            "delta_q_bar": float(baseline.delta_q_bar),
            "r_bar": float(baseline.r_bar),
            "plan_tau_bar": float(baseline.dim("plan").tau_bar),
            "sim_tau_bar": float(baseline.dim("sim").tau_bar),
        }

    @classmethod
    def _configure_stage_pool_baseline(
        cls,
        baseline: StageBaseline,
        *,
        pool_kind: str,
    ) -> None:
        """Apply strict, component-specific formal support to a stage pool."""

        remaining_work = cls._remaining_work_component_support(baseline)
        reasons = [
            reason
            for reason in str(baseline.formal_missing_reason or "").split(";")
            if reason
        ]
        if not bool(remaining_work["valid"]):
            reasons.append("insufficient_episode_stage_remaining_work_support")

        if pool_kind == "stability":
            sample_count = int(baseline.stability_n_samples)
            component_name = "stability"
            support_scope = "family_stage_stability_pool"
            source_modality = STABILITY_POOL_MODALITY
            if sample_count < int(baseline.formal_min_transitions):
                reasons.append("insufficient_stability_transitions")
        elif pool_kind == "recovery":
            sample_count = int(baseline.recovery_covariance_n_samples)
            component_name = "recovery"
            support_scope = "family_stage_recovery_pool"
            source_modality = RECOVERY_POOL_MODALITY
            if sample_count < int(baseline.formal_min_transitions):
                reasons.append("insufficient_recovery_transitions")
        else:  # pragma: no cover - internal programming error
            raise ValueError(f"unsupported StageBaseline pool kind: {pool_kind}")

        component = {
            "scope": support_scope,
            "valid": not reasons,
            "source_modality": source_modality,
            "family": str(baseline.family),
            "stage": int(baseline.stage),
            "n_trajectories": int(baseline.n_trajectories),
            "n_transitions": sample_count,
            "min_trajectories": int(baseline.formal_min_trajectories),
            "min_transitions": int(baseline.formal_min_transitions),
        }
        if pool_kind == "recovery":
            component["coordinate_system"] = "family_stage_pooled_normalizer"
            component["normalizers"] = cls._recovery_normalizer_payload(baseline)
            for group in ("cog", "phy", "debt"):
                baseline.recovery_covariance_scope[group] = "family_stage_pool"
                baseline.recovery_covariance_source[group] = {
                    "kind": "family_stage_pool",
                    "source_modality": RECOVERY_POOL_MODALITY,
                    "family": str(baseline.family),
                    "stage": int(baseline.stage),
                    "n_samples": sample_count,
                    "n_trajectories": int(baseline.n_trajectories),
                    "min_trajectories": int(baseline.formal_min_trajectories),
                    "min_transitions": int(baseline.formal_min_transitions),
                    "coordinate_system": "family_stage_pooled_normalizer",
                    "normalizers": cls._recovery_normalizer_payload(baseline),
                }

        baseline.formal_component_support = {
            "remaining_work": remaining_work,
            component_name: component,
            "tau": {
                "scope": "family_stage_pool",
                "valid": math.isfinite(float(baseline.tau_star))
                and float(baseline.tau_star) > 0.0,
                "source_modality": source_modality,
            },
        }
        # Terminal/unknown pools remain visible for audit but can never become
        # a formal runtime anchor.
        if int(baseline.stage) < 0 and "terminal_or_unknown_stage" not in reasons:
            reasons.append("terminal_or_unknown_stage")
        reasons = list(dict.fromkeys(reasons))
        baseline.formal_valid = not reasons
        baseline.formal_support_scope = (
            support_scope if baseline.formal_valid else "diagnostic"
        )
        baseline.formal_missing_reason = ";".join(reasons)
        component["valid"] = bool(baseline.formal_valid)

    @classmethod
    def _apply_hierarchical_component_support(
        cls,
        baselines: Mapping[Tuple[str, int, str], StageBaseline],
    ) -> int:
        """Promote sparse exact anchors using auditable same-stage components.

        The exact modality service time and episode x stage denominator remain
        local.  Recovery features, their normalizers, mean, and covariance are
        borrowed together from the same family x stage pool so runtime vectors
        stay in the coordinate system in which the covariance was fitted.
        """

        allowed_local_reasons = {
            "insufficient_independent_trajectories",
            "insufficient_transitions",
        }
        applied = 0
        for key, baseline in baselines.items():
            if (
                str(baseline.modality) in RESERVED_POOL_MODALITIES
                or baseline.formal_valid
                or int(baseline.stage) < 0
            ):
                continue
            reasons = {
                reason
                for reason in str(baseline.formal_missing_reason or "").split(";")
                if reason
            }
            if not reasons or not reasons.issubset(allowed_local_reasons):
                continue
            pool = baselines.get(
                (str(baseline.family), int(baseline.stage), RECOVERY_POOL_MODALITY)
            )
            if (
                not isinstance(pool, StageBaseline)
                or not pool.formal_valid
                or pool.formal_support_scope != "family_stage_recovery_pool"
            ):
                continue
            remaining_work = cls._remaining_work_component_support(baseline)
            if not bool(remaining_work["valid"]):
                continue

            # Copy the complete recovery coordinate system, not covariance
            # alone.  tau_star remains exact because it is the service-time
            # normalization in the outer C_rec integral, not a recovery-vector
            # feature normalizer.
            local_normalizers = cls._recovery_normalizer_payload(baseline)
            baseline.v_bar_channels = dict(pool.v_bar_channels)
            baseline.delta_p_bar = float(pool.delta_p_bar)
            baseline.delta_q_bar = float(pool.delta_q_bar)
            baseline.r_bar = float(pool.r_bar)
            for dimension in ("plan", "sim"):
                local_dim = baseline.dim(dimension)
                pooled_dim = pool.dim(dimension)
                baseline.by_dim[dimension] = StageBaselineDim(
                    tau_bar=float(pooled_dim.tau_bar),
                    W_rem_seg_bar=float(local_dim.W_rem_seg_bar),
                )
            baseline.recovery_mean = {
                group: list(values)
                for group, values in pool.recovery_mean.items()
            }
            baseline.recovery_covariance = {
                group: [list(row) for row in covariance]
                for group, covariance in pool.recovery_covariance.items()
            }
            baseline.recovery_covariance_n_samples = int(
                pool.recovery_covariance_n_samples
            )
            baseline.recovery_covariance_rank = dict(
                pool.recovery_covariance_rank
            )
            baseline.recovery_covariance_condition = dict(
                pool.recovery_covariance_condition
            )
            baseline.recovery_covariance_condition_reason = dict(
                pool.recovery_covariance_condition_reason
            )
            baseline.recovery_covariance_shrinkage = dict(
                pool.recovery_covariance_shrinkage
            )
            normalizers = cls._recovery_normalizer_payload(pool)
            for group in ("cog", "phy", "debt"):
                baseline.recovery_covariance_scope[group] = "family_stage_pool"
                baseline.recovery_covariance_source[group] = {
                    "kind": "family_stage_pool",
                    "source_modality": RECOVERY_POOL_MODALITY,
                    "family": str(baseline.family),
                    "stage": int(baseline.stage),
                    "n_samples": int(pool.recovery_covariance_n_samples),
                    "n_trajectories": int(pool.n_trajectories),
                    "min_trajectories": int(baseline.formal_min_trajectories),
                    "min_transitions": int(baseline.formal_min_transitions),
                    "coordinate_system": "family_stage_pooled_normalizer",
                    "normalizers": normalizers,
                    "local_diagnostic_normalizers": local_normalizers,
                    "local_sufficient_statistics_retained": True,
                    "rescued_local_reasons": sorted(reasons),
                }
            baseline.formal_component_support = {
                "remaining_work": remaining_work,
                "recovery": {
                    "scope": "family_stage_pool",
                    "valid": True,
                    "source_modality": RECOVERY_POOL_MODALITY,
                    "family": str(baseline.family),
                    "stage": int(baseline.stage),
                    "n_trajectories": int(pool.n_trajectories),
                    "n_transitions": int(pool.recovery_covariance_n_samples),
                    "min_trajectories": int(baseline.formal_min_trajectories),
                    "min_transitions": int(baseline.formal_min_transitions),
                    "coordinate_system": "family_stage_pooled_normalizer",
                    "local_diagnostic": {
                        "n_trajectories": int(baseline.n_trajectories),
                        "n_transitions": int(baseline.n_transitions),
                        "normalizers": local_normalizers,
                        "sufficient_statistics_retained": True,
                    },
                },
                "tau": {
                    "scope": "exact_stage_modality",
                    "valid": math.isfinite(float(baseline.tau_star))
                    and float(baseline.tau_star) > 0.0,
                    "source_modality": str(baseline.modality),
                },
            }
            baseline.formal_support_scope = "hierarchical_component_pool"
            baseline.formal_valid = True
            baseline.formal_missing_reason = ""
            applied += 1
        return applied

    @classmethod
    def _materialize_hierarchical_baselines(
        cls,
        baselines: Dict[Tuple[str, int, str], StageBaseline],
        exact_accumulators: Mapping[Tuple[str, int, str], "_Accumulator"],
        finalize: Any,
    ) -> int:
        stage_pools = cls._build_stage_pool_accumulators(exact_accumulators)
        for (family, stage), accumulator in stage_pools.items():
            stability_key = (family, int(stage), STABILITY_POOL_MODALITY)
            stability = finalize(stability_key, accumulator)
            cls._configure_stage_pool_baseline(stability, pool_kind="stability")
            baselines[stability_key] = stability

            recovery_key = (family, int(stage), RECOVERY_POOL_MODALITY)
            recovery = finalize(recovery_key, accumulator)
            cls._configure_stage_pool_baseline(recovery, pool_kind="recovery")
            baselines[recovery_key] = recovery
        return cls._apply_hierarchical_component_support(baselines)

    @staticmethod
    def _build_family_covariance_pools(
        baselines: Mapping[Tuple[str, int, str], StageBaseline],
    ) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
        """Pool local normalized moments across non-terminal stages."""

        raw_pools: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for baseline in baselines.values():
            if (
                int(baseline.stage) < 0
                or str(baseline.modality) in RESERVED_POOL_MODALITIES
            ):
                continue
            provenance = _normalized_trajectory_provenance(
                baseline.trajectory_provenance
            )
            for group in ("cog", "phy", "debt"):
                raw = baseline.recovery_sufficient_statistics.get(group)
                if not isinstance(raw, Mapping):
                    continue
                n_samples = int(raw.get("n_samples", 0) or 0)
                vector_sum = np.asarray(raw.get("sum", []), dtype=np.float64)
                outer_sum = np.asarray(raw.get("sum_outer", []), dtype=np.float64)
                if (
                    n_samples <= 0
                    or vector_sum.size <= 0
                    or outer_sum.shape != (vector_sum.size, vector_sum.size)
                ):
                    continue
                key = (baseline.family, baseline.modality, group)
                pool = raw_pools.setdefault(
                    key,
                    {
                        "n_samples": 0,
                        "sum": np.zeros_like(vector_sum),
                        "sum_outer": np.zeros_like(outer_sum),
                        "trajectory_ids": set(),
                        "trajectory_provenance": {},
                        "stages": set(),
                        "shape_valid": True,
                    },
                )
                if pool["sum"].shape != vector_sum.shape:
                    pool["shape_valid"] = False
                    continue
                pool["n_samples"] += n_samples
                pool["sum"] += vector_sum
                pool["sum_outer"] += outer_sum
                pool["stages"].add(int(baseline.stage))
                for trajectory_id in baseline.trajectory_ids:
                    trajectory_id = str(trajectory_id)
                    pool["trajectory_ids"].add(trajectory_id)
                    if trajectory_id in provenance:
                        existing = pool["trajectory_provenance"].get(trajectory_id)
                        if existing is not None and existing != provenance[trajectory_id]:
                            pool["shape_valid"] = False
                        pool["trajectory_provenance"][trajectory_id] = dict(
                            provenance[trajectory_id]
                        )

        pools: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for key, raw in raw_pools.items():
            trajectory_ids = set(raw["trajectory_ids"])
            provenance = dict(raw["trajectory_provenance"])
            duplicate_cells = _duplicate_episode_seed_records(provenance)
            valid = bool(
                raw["shape_valid"]
                and int(raw["n_samples"]) >= DEFAULT_FORMAL_MIN_TRANSITIONS
                and len(trajectory_ids) >= DEFAULT_FORMAL_MIN_TRAJECTORIES
                and not (trajectory_ids - set(provenance))
                and not duplicate_cells
            )
            stats = {
                "n_samples": int(raw["n_samples"]),
                "sum": raw["sum"].tolist(),
                "sum_outer": raw["sum_outer"].tolist(),
            }
            if valid:
                mean, covariance, shrinkage, rank, condition = (
                    _oas_from_sufficient_statistics(stats)
                )
            else:
                mean, covariance, shrinkage, rank, condition = (
                    [],
                    [],
                    None,
                    0,
                    None,
                )
            pools[key] = {
                "valid": valid,
                "stats": stats,
                "mean": mean,
                "covariance": covariance,
                "shrinkage": shrinkage,
                "rank": rank,
                "condition": condition,
                "n_trajectories": len(trajectory_ids),
                "stages": sorted(int(value) for value in raw["stages"]),
                "duplicate_episode_seed_trajectories": duplicate_cells,
            }
        return pools

    @staticmethod
    def _apply_family_covariance_shrinkage(
        baselines: Mapping[Tuple[str, int, str], StageBaseline],
        pools: Mapping[Tuple[str, str, str], Mapping[str, Any]],
    ) -> int:
        """Rescue only locally under-sampled exact non-terminal anchors."""

        allowed_local_reasons = {
            "insufficient_independent_trajectories",
            "insufficient_transitions",
        }
        applied = 0
        for baseline in baselines.values():
            reasons = {
                reason
                for reason in baseline.formal_missing_reason.split(";")
                if reason
            }
            if (
                baseline.formal_valid
                or int(baseline.stage) < 0
                or str(baseline.modality) in RESERVED_POOL_MODALITIES
                or not reasons
                or not reasons.issubset(allowed_local_reasons)
            ):
                continue
            provenance = _normalized_trajectory_provenance(
                baseline.trajectory_provenance
            )
            if (
                set(baseline.trajectory_ids) - set(provenance)
                or set(baseline.trajectory_ids)
                - set(baseline.remaining_work_by_trajectory)
                or _duplicate_episode_seed_records(provenance)
                or not any(
                    int(baseline.stage) in stage_values
                    for stage_values in baseline.W_rem_star_by_episode_stage.values()
                )
            ):
                continue
            group_pools = {
                group: pools.get((baseline.family, baseline.modality, group))
                for group in ("cog", "phy", "debt")
            }
            if not all(
                isinstance(pool, Mapping) and pool.get("valid") is True
                for pool in group_pools.values()
            ):
                continue
            local_reasons = sorted(reasons)
            group_counts: List[int] = []
            for group, pool in group_pools.items():
                assert isinstance(pool, Mapping)
                baseline.recovery_mean[group] = list(pool["mean"])
                baseline.recovery_covariance[group] = [
                    list(row) for row in pool["covariance"]
                ]
                baseline.recovery_covariance_rank[group] = int(pool["rank"])
                baseline.recovery_covariance_condition[group] = pool["condition"]
                baseline.recovery_covariance_condition_reason[group] = (
                    ""
                    if pool["condition"] is not None
                    else "rank_deficient_covariance"
                )
                baseline.recovery_covariance_shrinkage[group] = pool["shrinkage"]
                baseline.recovery_covariance_scope[group] = (
                    "family_modality_cross_stage"
                )
                baseline.recovery_covariance_source[group] = {
                    "kind": "family_modality_cross_stage",
                    "family": str(baseline.family),
                    "modality": str(baseline.modality),
                    "pooled_stages": list(pool["stages"]),
                    "n_samples": int(pool["stats"]["n_samples"]),
                    "n_trajectories": int(pool["n_trajectories"]),
                    "min_trajectories": DEFAULT_FORMAL_MIN_TRAJECTORIES,
                    "min_transitions": DEFAULT_FORMAL_MIN_TRANSITIONS,
                    "rescued_local_reasons": local_reasons,
                }
                group_counts.append(int(pool["stats"]["n_samples"]))
            baseline.recovery_covariance_n_samples = min(group_counts)
            baseline.formal_support_scope = "family_modality_cross_stage"
            baseline.formal_valid = True
            baseline.formal_missing_reason = ""
            applied += 1
        return applied

    @staticmethod
    def merge_baseline_maps(
        existing: Mapping[Tuple[str, int, str], StageBaseline],
        incoming: Mapping[Tuple[str, int, str], StageBaseline],
    ) -> Dict[Tuple[str, int, str], StageBaseline]:
        """Merge V3 baselines without changing formal statistical semantics.

        Recovery OAS is recomputed from additive raw moments, while W_rem* is
        recomputed from trajectory-identified anchor summaries. Other legacy
        scalar medians remain sample-weighted diagnostics.
        """

        # Persistent aggregation may continue an explicitly enabled family
        # shrinkage run.  Do not infer permission merely from under-sampling:
        # at least one input artifact must already carry the borrowed scope.
        family_shrinkage_requested = any(
            baseline.formal_support_scope == "family_modality_cross_stage"
            or "family_modality_cross_stage"
            in set(baseline.recovery_covariance_scope.values())
            for baseline in (*existing.values(), *incoming.values())
        )
        hierarchical_components_requested = any(
            str(baseline.modality) in RESERVED_POOL_MODALITIES
            or baseline.formal_support_scope
            in {
                "hierarchical_component_pool",
                "family_stage_recovery_pool",
                "family_stage_stability_pool",
            }
            for baseline in (*existing.values(), *incoming.values())
        )

        def _clone(baseline: StageBaseline) -> StageBaseline:
            return StageBaseline.from_dict(baseline.to_dict())

        def _weight(baseline: StageBaseline) -> float:
            return float(max(1, int(getattr(baseline, "n_samples", 0) or 0)))

        def _avg(a: float, b: float, wa: float, wb: float) -> float:
            return float((float(a) * wa + float(b) * wb) / max(1.0, wa + wb))

        def _merge_trajectory_provenance(
            *sources: Mapping[str, Mapping[str, Any]],
        ) -> Dict[str, Dict[str, Any]]:
            merged_provenance: Dict[str, Dict[str, Any]] = {}
            for source in sources:
                for trajectory_id, provenance in (
                    _normalized_trajectory_provenance(source).items()
                ):
                    existing_provenance = merged_provenance.get(trajectory_id)
                    if (
                        existing_provenance is not None
                        and existing_provenance != provenance
                    ):
                        raise ValueError(
                            "Conflicting provenance for clean trajectory "
                            f"{trajectory_id}"
                        )
                    merged_provenance[trajectory_id] = provenance
            return merged_provenance

        def _episode_stage_work_from_trajectories(
            *,
            stage: int,
            remaining_work: Mapping[str, float],
            provenance: Mapping[str, Mapping[str, Any]],
            fallback_maps: Sequence[Mapping[str, Mapping[int, float]]] = (),
        ) -> Dict[str, Dict[int, float]]:
            samples: Dict[str, List[float]] = defaultdict(list)
            for trajectory_id, value in remaining_work.items():
                record = provenance.get(str(trajectory_id))
                if not isinstance(record, Mapping):
                    continue
                episode_id = str(record.get("episode_id", ""))
                if episode_id:
                    samples[episode_id].append(float(value))
            episode_map = {
                episode_id: {
                    int(stage): float(
                        np.median(np.asarray(values, dtype=np.float64))
                    )
                }
                for episode_id, values in samples.items()
                if values
            }
            for fallback in fallback_maps:
                for episode_id, stage_values in fallback.items():
                    if str(episode_id) in episode_map:
                        continue
                    if int(stage) in stage_values:
                        episode_map[str(episode_id)] = {
                            int(stage): float(stage_values[int(stage)])
                        }
            return episode_map

        def _merge_stability_moments(
            left: StageBaseline,
            right: StageBaseline,
        ) -> Tuple[List[float], List[List[float]], int]:
            left_n = int(left.stability_n_samples or 0)
            right_n = int(right.stability_n_samples or 0)
            if left_n <= 0:
                return (
                    list(right.stability_mean),
                    [list(row) for row in right.stability_covariance],
                    right_n,
                )
            if right_n <= 0:
                return (
                    list(left.stability_mean),
                    [list(row) for row in left.stability_covariance],
                    left_n,
                )
            left_mean = np.asarray(left.stability_mean, dtype=np.float64)
            right_mean = np.asarray(right.stability_mean, dtype=np.float64)
            left_cov = np.asarray(left.stability_covariance, dtype=np.float64)
            right_cov = np.asarray(right.stability_covariance, dtype=np.float64)
            if (
                left_mean.shape != right_mean.shape
                or left_cov.shape != right_cov.shape
                or left_cov.shape != (left_mean.size, left_mean.size)
            ):
                # Incompatible schemas should not be mixed. Prefer the newer
                # incoming moments while preserving their real sample count.
                return (
                    list(right.stability_mean),
                    [list(row) for row in right.stability_covariance],
                    right_n,
                )
            total = left_n + right_n
            mean = (left_n * left_mean + right_n * right_mean) / float(total)
            left_shift = (left_mean - mean).reshape(-1, 1)
            right_shift = (right_mean - mean).reshape(-1, 1)
            covariance = (
                left_n * (left_cov + left_shift @ left_shift.T)
                + right_n * (right_cov + right_shift @ right_shift.T)
            ) / float(total)
            return mean.tolist(), covariance.tolist(), total

        merged: Dict[Tuple[str, int, str], StageBaseline] = {}
        for key in sorted(set(existing.keys()) | set(incoming.keys())):
            left = existing.get(key)
            right = incoming.get(key)
            if left is None and right is not None:
                merged[key] = _clone(right)
                continue
            if right is None and left is not None:
                merged[key] = _clone(left)
                continue
            if left is None or right is None:
                continue
            left_hashes = {str(value) for value in left.source_hashes}
            right_hashes = {str(value) for value in right.source_hashes}
            left_trajectories = {str(value) for value in left.trajectory_ids}
            right_trajectories = {str(value) for value in right.trajectory_ids}
            recovery_normalizers_match = all(
                math.isclose(
                    float(left_value),
                    float(right_value),
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-12,
                )
                for left_value, right_value in (
                    (left.delta_p_bar, right.delta_p_bar),
                    (left.delta_q_bar, right.delta_q_bar),
                    (left.r_bar, right.r_bar),
                    (left.dim("plan").tau_bar, right.dim("plan").tau_bar),
                    (left.dim("sim").tau_bar, right.dim("sim").tau_bar),
                    *(
                        (
                            left.v_bar_channels.get(channel, 0.0),
                            right.v_bar_channels.get(channel, 0.0),
                        )
                        for channel in ("pln", "per", "coord")
                    ),
                )
            )
            if right_trajectories and right_trajectories.issubset(left_trajectories):
                # Replaying the same clean export is an idempotent no-op.
                merged[key] = _clone(left)
                continue
            if left_trajectories & right_trajectories:
                raise ValueError(
                    "StageBaseline trajectory identities partially overlap; refusing "
                    "a summary merge that would double count clean evidence"
                )
            if (
                not right_trajectories
                and right_hashes
                and right_hashes.issubset(left_hashes)
            ):
                merged[key] = _clone(left)
                continue
            wa = _weight(left)
            wb = _weight(right)
            t_bar_keys = sorted(set(left.T_bar.keys()) | set(right.T_bar.keys()))
            dim_keys = sorted(
                set(left.by_dim.keys()) | set(right.by_dim.keys()) | set(BASELINE_DIMENSIONS)
            )
            channel_keys = sorted(
                set(left.v_bar_channels.keys()) | set(right.v_bar_channels.keys())
            )
            stability_mean, stability_covariance, stability_n_samples = (
                _merge_stability_moments(left, right)
            )
            recovery_mean: Dict[str, List[float]] = {}
            recovery_covariance: Dict[str, List[List[float]]] = {}
            recovery_sufficient_statistics: Dict[str, Dict[str, Any]] = {}
            recovery_group_counts: List[int] = []
            covariance_rank: Dict[str, int] = {}
            covariance_condition: Dict[str, Optional[float]] = {}
            covariance_condition_reason: Dict[str, str] = {}
            covariance_shrinkage: Dict[str, Optional[float]] = {}
            covariance_scope: Dict[str, str] = {}
            covariance_source: Dict[str, Dict[str, Any]] = {}
            recovery_statistics_missing: List[str] = []

            def _valid_stats(
                baseline: StageBaseline,
                group: str,
            ) -> Optional[Dict[str, Any]]:
                raw = baseline.recovery_sufficient_statistics.get(group)
                if not isinstance(raw, Mapping):
                    return None
                n_samples = int(raw.get("n_samples", 0) or 0)
                vector_sum = np.asarray(raw.get("sum", []), dtype=np.float64)
                outer_sum = np.asarray(raw.get("sum_outer", []), dtype=np.float64)
                if (
                    n_samples <= 0
                    or vector_sum.size <= 0
                    or outer_sum.shape != (vector_sum.size, vector_sum.size)
                ):
                    return None
                return {
                    "n_samples": n_samples,
                    "sum": vector_sum.tolist(),
                    "sum_outer": outer_sum.tolist(),
                }

            for group in sorted(
                set(left.recovery_covariance)
                | set(right.recovery_covariance)
                | set(left.recovery_sufficient_statistics)
                | set(right.recovery_sufficient_statistics)
            ):
                left_stats = _valid_stats(left, group)
                right_stats = _valid_stats(right, group)
                merged_stats: Optional[Dict[str, Any]] = None
                if left_stats is not None and right_stats is not None:
                    left_sum = np.asarray(left_stats["sum"], dtype=np.float64)
                    right_sum = np.asarray(right_stats["sum"], dtype=np.float64)
                    left_outer = np.asarray(left_stats["sum_outer"], dtype=np.float64)
                    right_outer = np.asarray(right_stats["sum_outer"], dtype=np.float64)
                    if left_sum.shape != right_sum.shape:
                        recovery_statistics_missing.append(group)
                    else:
                        merged_stats = {
                            "n_samples": int(left_stats["n_samples"])
                            + int(right_stats["n_samples"]),
                            "sum": (left_sum + right_sum).tolist(),
                            "sum_outer": (left_outer + right_outer).tolist(),
                        }
                elif left_stats is not None and group not in right.recovery_covariance:
                    merged_stats = left_stats
                elif right_stats is not None and group not in left.recovery_covariance:
                    merged_stats = right_stats
                else:
                    recovery_statistics_missing.append(group)

                if merged_stats is None:
                    # Never average already-shrunk covariances. Retain one side
                    # only as diagnostic evidence and invalidate formal use.
                    source = right if group in right.recovery_covariance else left
                    recovery_mean[group] = list(source.recovery_mean.get(group, []))
                    recovery_covariance[group] = [
                        list(row)
                        for row in source.recovery_covariance.get(group, [])
                    ]
                    covariance_rank[group] = int(
                        source.recovery_covariance_rank.get(group, 0) or 0
                    )
                    covariance_condition[group] = (
                        source.recovery_covariance_condition.get(group)
                    )
                    covariance_condition_reason[group] = (
                        "sufficient_statistics_missing"
                    )
                    covariance_shrinkage[group] = (
                        source.recovery_covariance_shrinkage.get(group)
                    )
                    covariance_scope[group] = "diagnostic_unmerged"
                    covariance_source[group] = {
                        "kind": "sufficient_statistics_missing"
                    }
                    continue

                mean, covariance, shrinkage, rank, condition = (
                    _oas_from_sufficient_statistics(merged_stats)
                )
                recovery_sufficient_statistics[group] = merged_stats
                recovery_mean[group] = mean
                recovery_covariance[group] = covariance
                recovery_group_counts.append(int(merged_stats["n_samples"]))
                covariance_rank[group] = rank
                covariance_condition[group] = condition
                covariance_condition_reason[group] = (
                    "" if condition is not None else "rank_deficient_covariance"
                )
                covariance_shrinkage[group] = shrinkage
                covariance_scope[group] = "stage_exact_merged"
                covariance_source[group] = {
                    "kind": "stage_exact_merged",
                    "family": str(right.family),
                    "stage": int(right.stage),
                    "modality": str(right.modality),
                    "n_samples": int(merged_stats["n_samples"]),
                }
            by_dim = {
                dim: StageBaselineDim(
                    tau_bar=_avg(left.dim(dim).tau_bar, right.dim(dim).tau_bar, wa, wb),
                    W_rem_seg_bar=_avg(
                        left.dim(dim).W_rem_seg_bar,
                        right.dim(dim).W_rem_seg_bar,
                        wa,
                        wb,
                    ),
                )
                for dim in dim_keys
            }
            trajectory_ids = sorted(
                {str(value) for value in left.trajectory_ids}
                | {str(value) for value in right.trajectory_ids}
            )
            seed_ids = sorted(
                {int(value) for value in left.seed_ids}
                | {int(value) for value in right.seed_ids}
            )
            source_hashes = sorted(left_hashes | right_hashes)
            trajectory_provenance = _merge_trajectory_provenance(
                left.trajectory_provenance,
                right.trajectory_provenance,
            )
            remaining_work_by_trajectory = {
                str(trajectory_id): float(value)
                for trajectory_id, value in left.remaining_work_by_trajectory.items()
            }
            for trajectory_id, value in right.remaining_work_by_trajectory.items():
                trajectory_id = str(trajectory_id)
                if (
                    trajectory_id in remaining_work_by_trajectory
                    and not math.isclose(
                        remaining_work_by_trajectory[trajectory_id],
                        float(value),
                        rel_tol=1.0e-12,
                        abs_tol=1.0e-12,
                    )
                ):
                    raise ValueError(
                        "Conflicting remaining-work summaries for trajectory "
                        f"{trajectory_id}"
                    )
                remaining_work_by_trajectory[trajectory_id] = float(value)
            W_rem_star_by_episode_stage = _episode_stage_work_from_trajectories(
                stage=int(right.stage),
                remaining_work=remaining_work_by_trajectory,
                provenance=trajectory_provenance,
                fallback_maps=(
                    left.W_rem_star_by_episode_stage,
                    right.W_rem_star_by_episode_stage,
                ),
            )
            W_rem_support_by_episode_stage: Dict[str, Dict[int, int]] = {}
            for episode_id, stage_values in W_rem_star_by_episode_stage.items():
                support = sum(
                    1
                    for trajectory_id in remaining_work_by_trajectory
                    if str(
                        trajectory_provenance.get(str(trajectory_id), {}).get(
                            "episode_id", ""
                        )
                    )
                    == str(episode_id)
                )
                if support <= 0:
                    support = max(
                        int(
                            left.W_rem_support_by_episode_stage.get(
                                str(episode_id), {}
                            ).get(int(right.stage), 0)
                        ),
                        int(
                            right.W_rem_support_by_episode_stage.get(
                                str(episode_id), {}
                            ).get(int(right.stage), 0)
                        ),
                    )
                W_rem_support_by_episode_stage[str(episode_id)] = {
                    int(stage_id): int(support)
                    for stage_id in stage_values
                }
            episode_stage_values = [
                stage_values[int(right.stage)]
                for stage_values in W_rem_star_by_episode_stage.values()
                if int(right.stage) in stage_values
            ]
            if episode_stage_values:
                merged_w_rem_star = max(
                    1.0,
                    float(
                        np.median(
                            np.asarray(episode_stage_values, dtype=np.float64)
                        )
                    ),
                )
            elif remaining_work_by_trajectory:
                merged_w_rem_star = max(
                    1.0,
                    float(
                        np.median(
                            np.asarray(
                                list(remaining_work_by_trajectory.values()),
                                dtype=np.float64,
                            )
                        )
                    ),
                )
            else:
                merged_w_rem_star = _avg(
                    left.W_rem_star_swe,
                    right.W_rem_star_swe,
                    wa,
                    wb,
                )
            duplicate_episode_seed_trajectories = (
                _duplicate_episode_seed_records(trajectory_provenance)
            )
            merged_transitions = int(left.n_transitions or left.n_samples) + int(
                right.n_transitions or right.n_samples
            )
            min_trajectories = max(
                int(left.formal_min_trajectories),
                int(right.formal_min_trajectories),
            )
            min_transitions = max(
                int(left.formal_min_transitions),
                int(right.formal_min_transitions),
            )
            formal_reasons: List[str] = []
            if int(right.stage) < 0:
                formal_reasons.append("terminal_or_unknown_stage")
            if recovery_statistics_missing:
                formal_reasons.append("recovery_sufficient_statistics_missing")
            if trajectory_ids:
                if not recovery_normalizers_match:
                    formal_reasons.append("recovery_feature_normalizer_mismatch")
                if len(trajectory_ids) < min_trajectories:
                    formal_reasons.append("insufficient_independent_trajectories")
                if merged_transitions < min_transitions:
                    formal_reasons.append("insufficient_transitions")
                if set(trajectory_ids) - set(remaining_work_by_trajectory):
                    formal_reasons.append("remaining_work_trajectory_summary_missing")
                if set(trajectory_ids) - set(trajectory_provenance):
                    formal_reasons.append("trajectory_provenance_missing")
                if not any(
                    int(right.stage) in stage_values
                    for stage_values in W_rem_star_by_episode_stage.values()
                ):
                    formal_reasons.append("episode_stage_remaining_work_missing")
                if duplicate_episode_seed_trajectories:
                    formal_reasons.append("duplicate_episode_seed_trajectories")
                formal_valid = not formal_reasons
            else:
                # Trusted programmatic baselines without provenance remain
                # compatible; all estimator-produced V3 baselines carry it.
                formal_valid = bool(left.formal_valid and right.formal_valid)
                if not formal_valid:
                    formal_reasons.append("formal_provenance_missing")

            merged[key] = StageBaseline(
                family=right.family,
                stage=int(right.stage),
                modality=right.modality,
                tau_star=_avg(left.tau_star, right.tau_star, wa, wb),
                T_bar={
                    name: _avg(
                        left.T_bar.get(name, 0.0),
                        right.T_bar.get(name, 0.0),
                        wa,
                        wb,
                    )
                    for name in t_bar_keys
                },
                delta_p_bar=_avg(left.delta_p_bar, right.delta_p_bar, wa, wb),
                delta_q_bar=_avg(left.delta_q_bar, right.delta_q_bar, wa, wb),
                r_bar=_avg(left.r_bar, right.r_bar, wa, wb),
                W_rem_seg_bar=_avg(left.W_rem_seg_bar, right.W_rem_seg_bar, wa, wb),
                W_rem_star_swe=merged_w_rem_star,
                by_dim=by_dim,
                v_bar_channels={
                    name: _avg(
                        left.v_bar_channels.get(name, 0.0),
                        right.v_bar_channels.get(name, 0.0),
                        wa,
                        wb,
                    )
                    for name in channel_keys
                },
                stability_feature_names=list(
                    right.stability_feature_names
                    or left.stability_feature_names
                    or STABILITY_FEATURE_NAMES
                ),
                stability_mean=stability_mean,
                stability_covariance=stability_covariance,
                stability_n_samples=stability_n_samples,
                recovery_mean=recovery_mean,
                recovery_covariance=recovery_covariance,
                recovery_covariance_n_samples=(
                    min(recovery_group_counts) if recovery_group_counts else 0
                ),
                recovery_sufficient_statistics=recovery_sufficient_statistics,
                n_transitions=merged_transitions,
                n_trajectories=len(trajectory_ids),
                n_seeds=len(seed_ids),
                trajectory_ids=trajectory_ids,
                seed_ids=seed_ids,
                source_hashes=source_hashes,
                trajectory_provenance=trajectory_provenance,
                remaining_work_by_trajectory=remaining_work_by_trajectory,
                W_rem_star_by_episode_stage=W_rem_star_by_episode_stage,
                W_rem_support_by_episode_stage=(
                    W_rem_support_by_episode_stage
                ),
                duplicate_episode_seed_trajectories=(
                    duplicate_episode_seed_trajectories
                ),
                recovery_covariance_rank=covariance_rank,
                recovery_covariance_condition=covariance_condition,
                recovery_covariance_condition_reason=covariance_condition_reason,
                recovery_covariance_shrinkage=covariance_shrinkage,
                recovery_covariance_scope=covariance_scope,
                recovery_covariance_source=covariance_source,
                formal_support_scope=(
                    "exact_stage_merged" if formal_valid else "diagnostic"
                ),
                formal_min_trajectories=min_trajectories,
                formal_min_transitions=min_transitions,
                formal_valid=formal_valid,
                formal_missing_reason=";".join(formal_reasons),
                formal_component_support={},
                n_samples=int(left.n_samples) + int(right.n_samples),
            )

        # A stage continuation is independent of the currently active
        # modality.  Synchronize the union after all anchor keys are merged so
        # a trajectory that lacks one modality still contributes its episode x
        # stage denominator to every sibling modality baseline.
        by_stage: Dict[Tuple[str, int], List[StageBaseline]] = defaultdict(list)
        for baseline in merged.values():
            by_stage[(baseline.family, int(baseline.stage))].append(baseline)
        for (_family, stage), stage_baselines in by_stage.items():
            remaining_work: Dict[str, float] = {}
            provenance = _merge_trajectory_provenance(
                *(baseline.trajectory_provenance for baseline in stage_baselines)
            )
            fallback_maps: List[Mapping[str, Mapping[int, float]]] = []
            for baseline in stage_baselines:
                fallback_maps.append(baseline.W_rem_star_by_episode_stage)
                for trajectory_id, value in (
                    baseline.remaining_work_by_trajectory.items()
                ):
                    if (
                        trajectory_id in remaining_work
                        and not math.isclose(
                            remaining_work[trajectory_id],
                            float(value),
                            rel_tol=1.0e-12,
                            abs_tol=1.0e-12,
                        )
                    ):
                        raise ValueError(
                            "Conflicting remaining-work summaries for trajectory "
                            f"{trajectory_id}"
                        )
                    remaining_work[str(trajectory_id)] = float(value)
            episode_map = _episode_stage_work_from_trajectories(
                stage=int(stage),
                remaining_work=remaining_work,
                provenance=provenance,
                fallback_maps=fallback_maps,
            )
            episode_values = [
                stage_values[int(stage)]
                for stage_values in episode_map.values()
                if int(stage) in stage_values
            ]
            if episode_values:
                scalar_w_rem = max(
                    1.0,
                    float(np.median(np.asarray(episode_values, dtype=np.float64))),
                )
            elif remaining_work:
                scalar_w_rem = max(
                    1.0,
                    float(
                        np.median(
                            np.asarray(
                                list(remaining_work.values()), dtype=np.float64
                            )
                        )
                    ),
                )
            else:
                scalar_w_rem = max(
                    1.0,
                    float(
                        np.median(
                            np.asarray(
                                [b.W_rem_star_swe for b in stage_baselines],
                                dtype=np.float64,
                            )
                        )
                    ),
                )
            duplicate_cells = _duplicate_episode_seed_records(provenance)
            support_map = {
                str(episode_id): {
                    int(stage): sum(
                        1
                        for trajectory_id in remaining_work
                        if str(
                            provenance.get(str(trajectory_id), {}).get(
                                "episode_id", ""
                            )
                        )
                        == str(episode_id)
                    )
                }
                for episode_id in episode_map
            }
            for baseline in stage_baselines:
                baseline.remaining_work_by_trajectory = dict(remaining_work)
                baseline.trajectory_provenance = {
                    trajectory_id: dict(record)
                    for trajectory_id, record in provenance.items()
                }
                baseline.W_rem_star_by_episode_stage = {
                    episode_id: dict(stage_values)
                    for episode_id, stage_values in episode_map.items()
                }
                baseline.W_rem_support_by_episode_stage = {
                    episode_id: dict(stage_values)
                    for episode_id, stage_values in support_map.items()
                }
                baseline.W_rem_star_swe = scalar_w_rem
                baseline.duplicate_episode_seed_trajectories = [
                    dict(record) for record in duplicate_cells
                ]
                reasons = [
                    reason
                    for reason in baseline.formal_missing_reason.split(";")
                    if reason
                ]
                if set(baseline.trajectory_ids) - set(provenance):
                    if "trajectory_provenance_missing" not in reasons:
                        reasons.append("trajectory_provenance_missing")
                    baseline.formal_valid = False
                if set(baseline.trajectory_ids) - set(remaining_work):
                    if "remaining_work_trajectory_summary_missing" not in reasons:
                        reasons.append("remaining_work_trajectory_summary_missing")
                    baseline.formal_valid = False
                if not any(
                    int(stage) in stage_values
                    for stage_values in episode_map.values()
                ):
                    if "episode_stage_remaining_work_missing" not in reasons:
                        reasons.append("episode_stage_remaining_work_missing")
                    baseline.formal_valid = False
                if duplicate_cells:
                    if "duplicate_episode_seed_trajectories" not in reasons:
                        reasons.append("duplicate_episode_seed_trajectories")
                    baseline.formal_valid = False
                if not baseline.formal_valid:
                    baseline.formal_support_scope = "diagnostic"
                baseline.formal_missing_reason = ";".join(reasons)

        if hierarchical_components_requested:
            for baseline in merged.values():
                if baseline.modality == STABILITY_POOL_MODALITY:
                    StageBaselineEstimator._configure_stage_pool_baseline(
                        baseline,
                        pool_kind="stability",
                    )
                elif baseline.modality == RECOVERY_POOL_MODALITY:
                    StageBaselineEstimator._configure_stage_pool_baseline(
                        baseline,
                        pool_kind="recovery",
                    )
            StageBaselineEstimator._apply_hierarchical_component_support(merged)

        if family_shrinkage_requested:
            # Pools are rebuilt exclusively from local additive moments.  A
            # borrowed runtime covariance is never reinterpreted as local
            # evidence during persistent aggregation.
            family_pools = StageBaselineEstimator._build_family_covariance_pools(
                merged
            )
            StageBaselineEstimator._apply_family_covariance_shrinkage(
                merged,
                family_pools,
            )
        return merged

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------
    write = staticmethod(artifact_io.write)

    artifact_status = staticmethod(artifact_io.artifact_status)

    load = staticmethod(artifact_io.load)
