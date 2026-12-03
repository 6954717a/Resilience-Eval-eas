"""Episode recovery calculation over tracker evidence and a baseline provider."""
from __future__ import annotations
import logging
from typing import Any, Dict, List, TYPE_CHECKING
from habitat_llm.evaluation.stage_baseline import baseline_episode_matches
if TYPE_CHECKING:
    from habitat_llm.evaluation.analysis.collection import (EpisodeMetrics)
logger = logging.getLogger(__name__)

class ReboundEpisodeEvaluator:
    def __init__(self, collector, baseline_provider):
        self.rebound_collector = collector
        self.baseline_provider = baseline_provider

    def evaluate(
        self,
        *,
        episode_metrics: EpisodeMetrics,
        planner_infos: List[Dict[str, Any]],
        info: Dict[str, Any],
    ) -> None:
        """Run the multidim ``C_rec`` pipeline on the tracker summary, if any.

        Populates ``episode_metrics.rebound`` with raw tracker diagnostics plus
        formal ``C_rec`` metrics. Tracker windows remain visible even when the
        clean baseline is missing; only the formal recovery-window fields
        depend on the baseline.
        """
        # Accept both the canonical underscored key (current behaviour) and
        # the legacy ``rebound_tracker_summary`` key for backwards.
        tracker_summary = None
        if isinstance(info, dict):
            tracker_summary = (
                info.get("_rebound_tracker_summary")
                or info.get("rebound_tracker_summary")
            )
        if not tracker_summary:
            if episode_metrics.rebound is not None:
                episode_metrics.rebound.c_rec_valid = False
                episode_metrics.rebound.c_rec_missing_reason = (
                    "rebound_tracker_summary_missing"
                )
            return
        if episode_metrics.rebound is None:
            return

        rebound_metrics = episode_metrics.rebound
        tracker_windows = list(tracker_summary.get("windows") or [])
        tracker_window_count = int(len(tracker_windows))
        tracker_window_open_final = bool(
            tracker_summary.get("window_open_final")
            or tracker_summary.get("rebound_window_open")
        )
        rebound_metrics.template_distribution = dict(
            tracker_summary.get("template_distribution") or {}
        )
        rebound_metrics.num_template_events = int(
            tracker_summary.get("total_events") or 0
        )
        rebound_metrics.rebound_events = tracker_windows
        rebound_metrics.tracker_window_count = tracker_window_count
        rebound_metrics.tracker_window_open_final = tracker_window_open_final

        baselines = self.baseline_provider.load()
        alignment_reason = self.baseline_provider.reason
        episode_id = str(tracker_summary.get("episode_id") or "")
        if not episode_id:
            transitions = tracker_summary.get("transitions") or planner_infos
            if transitions and isinstance(transitions[0], dict):
                episode_id = str(transitions[0].get("episode_id") or "")
        if baselines and episode_id and not baseline_episode_matches(
            self.baseline_provider.metadata, episode_id
        ):
            baselines = {}
            alignment_reason = "stage_baseline_episode_mismatch"
        rebound_metrics.baseline_loaded = bool(baselines)
        if (
            not baselines
            and tracker_window_count > 0
            and alignment_reason
            not in {
                "stage_baseline_calibration_in_progress",
                "stage_baseline_not_used_for_critic_training",
            }
        ):
            logger.warning(
                "Rebound tracker detected %d raw window(s) but no stage baseline "
                "was loaded from %s; formal C_rec will be marked invalid rather than zero.",
                tracker_window_count,
                self.baseline_provider._stage_baselines_path,
            )
        try:
            episode_metrics.rebound = self.rebound_collector.compute_stage_crec_multidim(
                transitions=(tracker_summary.get("transitions") or planner_infos),
                baselines=baselines,
                tracker_summary=tracker_summary,
                metrics=episode_metrics.rebound,
            )
            if alignment_reason and not episode_metrics.rebound.c_rec_valid:
                episode_metrics.rebound.c_rec_missing_reason = alignment_reason
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("compute_stage_crec_multidim failed: %s", exc)
            rebound_metrics.c_rec_valid = False
            rebound_metrics.c_rec_missing_reason = (
                f"c_rec_computation_error:{type(exc).__name__}"
            )
