"""Episode evidence recording and diagnostic selection, independent of export."""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
import pickle
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from habitat_llm.evaluation.recording import (snapshots as critic_records)


@dataclass(frozen=True)
class RecordedEpisode:
    transitions: tuple
    feature_schema: dict
    focus_records: dict


@dataclass
class CriticEpisodeResult:
    recording: RecordedEpisode
    values: np.ndarray
    next_values: np.ndarray
    value_features: np.ndarray
    next_value_features: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    td_errors: np.ndarray
    metadata: dict
    offline_analysis: dict = field(default_factory=dict)


class FocusSelection:
    """Select diagnostic events using simulation clocks and shared event rules."""

    def __init__(self, config):
        config = config.get("recording", {})
        self.focus_mode = "replan_window"
        self.pre_sim_steps = max(0, int(config.get("pre_sim_steps", 2)))
        self.post_sim_steps = max(0, int(config.get("post_sim_steps", 2)))
        self.keep_first_last = bool(config.get("keep_first_last", True))
        self.keep_progress_transitions = bool(config.get("keep_progress_transitions", True))
        self.keep_response_transitions = bool(config.get("keep_response_transitions", True))
        self.keep_success_transition = bool(config.get("keep_success_transition", True))
        self.keep_td_error_topk = max(0, int(config.get("keep_td_error_topk", 4)))
        self.max_selected_transitions = max(1, int(config.get("max_selected_transitions", 96)))
        self.progress_delta_threshold = float(config.get("progress_delta_threshold", 1e-6))

    def _add_replan_window_tags(
        self,
        transitions: List[Dict[str, Any]],
        tags_by_index: Dict[int, set],
    ) -> None:
        if not transitions:
            return
        replan_anchor_indices: List[int] = []
        previous_planning_step: Optional[int] = None
        for index, transition in enumerate(transitions):
            planning_step = critic_records._info_planning_step_count(transition.get("info"))
            if previous_planning_step is None:
                previous_planning_step = planning_step
                continue
            if planning_step != previous_planning_step:
                replan_anchor_indices.append(index)
            previous_planning_step = planning_step

        sim_steps = [
            critic_records._info_sim_step_count(transition.get("info")) for transition in transitions
        ]
        for anchor_index in replan_anchor_indices:
            anchor_sim_step = sim_steps[anchor_index]
            tags_by_index.setdefault(anchor_index, set()).add("replan_anchor")
            for index, sim_step in enumerate(sim_steps):
                delta = sim_step - anchor_sim_step
                if delta < 0 and abs(delta) <= self.pre_sim_steps:
                    tags_by_index.setdefault(index, set()).add("replan_pre_window")
                elif delta > 0 and delta <= self.post_sim_steps:
                    tags_by_index.setdefault(index, set()).add("replan_post_window")

    def _add_progress_and_response_tags(
        self,
        transitions: List[Dict[str, Any]],
        tags_by_index: Dict[int, set],
    ) -> None:
        previous_progress: Optional[float] = None
        previous_success: Optional[float] = None
        for index, transition in enumerate(transitions):
            info = transition.get("info")
            progress = critic_records._info_progress(info)
            success = critic_records._safe_float((info or {}).get("task_state_success"), 0.0)
            if (
                self.keep_progress_transitions
                and previous_progress is not None
                and abs(progress - previous_progress)
                > self.progress_delta_threshold
            ):
                tags_by_index.setdefault(index, set()).add("progress_change")
            if (
                self.keep_success_transition
                and previous_success is not None
                and success != previous_success
            ):
                tags_by_index.setdefault(index, set()).add("success_change")
            if (
                self.keep_response_transitions
                and critic_records._recent_response_text(info)
            ):
                tags_by_index.setdefault(index, set()).add("response_event")
            previous_progress = progress
            previous_success = success

    def _add_td_error_tags(
        self,
        td_errors: np.ndarray,
        tags_by_index: Dict[int, set],
    ) -> None:
        if self.keep_td_error_topk <= 0 or td_errors.size == 0:
            return
        ranked = np.argsort(np.abs(td_errors))[::-1][: self.keep_td_error_topk]
        for raw_index in ranked.tolist():
            index = int(raw_index)
            tags_by_index.setdefault(index, set()).add("td_error_peak")

    def select(
        self,
        transitions: List[Dict[str, Any]],
        td_errors: np.ndarray,
        *,
        include_full_trajectory: bool = False,
    ) -> Tuple[List[int], Dict[int, List[str]], Dict[str, Any]]:
        tags_by_index: Dict[int, set] = {}
        total_transitions = len(transitions)
        if total_transitions == 0:
            return [], {}, {
                "focus_mode": self.focus_mode,
                "total_transitions": 0,
                "selected_transitions": 0,
                "selection_reason_counts": {},
            }

        if self.keep_first_last:
            tags_by_index.setdefault(0, set()).add("episode_start")
            tags_by_index.setdefault(total_transitions - 1, set()).add("episode_end")

        self._add_replan_window_tags(transitions, tags_by_index)
        self._add_progress_and_response_tags(transitions, tags_by_index)
        self._add_td_error_tags(td_errors, tags_by_index)

        full_trajectory = include_full_trajectory
        if full_trajectory:
            for index in range(total_transitions):
                tags_by_index.setdefault(index, set()).add("stability_trajectory")

        selected_items = sorted(
            tags_by_index.items(),
            key=lambda item: (
                critic_records._info_sim_step_count(transitions[item[0]].get("info")),
                item[0],
            ),
        )
        if (
            not full_trajectory
            and len(selected_items) > self.max_selected_transitions
        ):
            selected_items = selected_items[: self.max_selected_transitions]

        tags_output = {
            index: sorted(list(reason_tags))
            for index, reason_tags in selected_items
        }
        reason_counter = Counter(
            reason
            for reasons in tags_output.values()
            for reason in reasons
        )
        summary = {
            "focus_mode": self.focus_mode,
            "total_transitions": total_transitions,
            "selected_transitions": len(selected_items),
            "selection_reason_counts": dict(reason_counter),
            "replan_pre_sim_steps": self.pre_sim_steps,
            "replan_post_sim_steps": self.post_sim_steps,
            "max_selected_transitions": self.max_selected_transitions,
            "full_stability_trajectory": full_trajectory,
        }
        return list(tags_output.keys()), tags_output, summary

class CriticEpisodeRecorder:
    """Keep the exact numeric trajectory and a private journal of rich events."""

    def __init__(self, selection: FocusSelection):
        self.selection = selection
        self._journal = None
        self.reset()

    def reset(self):
        if self._journal is not None:
            self._journal.close()
        self._journal = None
        self.transitions = []
        self._episode_feature_schema = {}
        self._recent = deque()
        self._written = set()
        self._last = None
        self._post_until = None

    def record(self, *, state_vec, next_state_vec, action, reward_env,
               reward_shaped, done, info, state, next_state, state_artifacts,
               next_state_artifacts, task_family):
        compact_info = deepcopy(critic_records._compact_transition_info(info))
        index = len(self.transitions)
        transition = {
            "state_vec": state_vec, "next_state_vec": next_state_vec,
            "action": critic_records._action_to_text(action),
            "reward_env": float(reward_env), "reward_shaped": float(reward_shaped),
            "done": bool(done), "info": compact_info, "task_family": task_family,
            "state_artifacts": self._compact_encode_artifacts(state_artifacts),
            "next_state_artifacts": self._compact_encode_artifacts(next_state_artifacts),
        }
        candidate = deepcopy({
            "transition_index": index,
            "episode_id": compact_info.get("episode_id"),
            "episode_filename": compact_info.get("episode_filename"),
            "sim_step_count": critic_records._info_sim_step_count(compact_info),
            "planning_step_count": critic_records._info_planning_step_count(compact_info),
            "task_family": task_family, "action": transition["action"],
            "reward_env": float(reward_env), "reward_shaped": float(reward_shaped),
            "done": bool(done),
            "info_snapshot": critic_records.snapshot_info(compact_info),
            "state": critic_records.snapshot_world_state(state),
            "next_state": critic_records.snapshot_world_state(next_state),
            "state_artifacts": dict(state_artifacts or {}),
            "next_state_artifacts": dict(next_state_artifacts or {}),
        })
        previous = self.transitions[-1:]
        self.transitions.append(transition)
        sim_step = candidate["sim_step_count"]
        while self._recent and sim_step - self._recent[0][1]["sim_step_count"] > self.selection.pre_sim_steps:
            self._recent.popleft()
        tags = {}
        self.selection._add_progress_and_response_tags(previous + [transition], tags)
        event = bool(tags.get(len(previous)))
        replan = bool(previous and critic_records._info_planning_step_count(previous[0]["info"]) != candidate["planning_step_count"])
        if replan:
            for previous_index, previous_candidate in self._recent:
                self._write(previous_index, previous_candidate)
            self._post_until = sim_step + self.selection.post_sim_steps
        if (event or replan or
            (self.selection.keep_first_last and (index == 0 or done)) or
            (self._post_until is not None and sim_step <= self._post_until)):
            self._write(index, candidate)
        self._recent.append((index, candidate))
        # Repeated simulation clocks are bounded by the configured context size.
        while len(self._recent) > max(1, self.selection.pre_sim_steps + 1):
            self._recent.popleft()
        self._last = (index, candidate)

    def _write(self, index, candidate):
        if index in self._written:
            return
        if self._journal is None:
            self._journal = tempfile.TemporaryFile(mode="w+b")
        pickle.dump(candidate, self._journal, protocol=pickle.HIGHEST_PROTOCOL)
        self._written.add(index)

    def finish(self, *, force_done=False):
        if force_done and self.transitions:
            self.transitions[-1]["done"] = True
        if self._last is not None and self.selection.keep_first_last:
            self._write(*self._last)
        focus_records = {}
        if self._journal is not None:
            self._journal.seek(0)
            while True:
                try:
                    candidate = pickle.load(self._journal)
                except EOFError:
                    break
                index = candidate["transition_index"]
                candidate["done"] = self.transitions[index]["done"]
                focus_records[index] = candidate
        result = RecordedEpisode(tuple(self.transitions), self._episode_feature_schema, focus_records)
        self.reset()
        return result

    def _compact_encode_artifacts(
        self,
        artifacts: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Convert the full encoder audit record to small fixed-size arrays/hashes."""
        if not isinstance(artifacts, Mapping):
            return {}
        compact = {
            key: artifacts.get(key)
            for key in (
                "feature_schema_version",
                "input_variant",
                "context_variant",
                "world_state_hash",
                "task_context_hash",
                "text_desc_hash",
                "semantic_text_hash",
            )
            if artifacts.get(key) is not None
        }
        for key in ("numerical_features", "state_vector"):
            values = artifacts.get(key, [])
            if values is None:
                values = []
            compact[key] = np.array(values, dtype=np.float32, copy=True)
        if not self._episode_feature_schema:
            self._episode_feature_schema = {
                "version": artifacts.get("feature_schema_version", ""),
                "feature_names": list(artifacts.get("feature_names", []) or []),
                "feature_categories": list(
                    artifacts.get("feature_categories", []) or []
                ),
            }
        return compact

def _build_llm_action_summary(
    transition: Mapping[str, Any],
    tags: List[str],
) -> Dict[str, Any]:
    info = transition.get("info", {}) or {}
    return {
        "action_type": critic_records._action_to_text(transition.get("action")),
        "sim_step_count": critic_records._info_sim_step_count(info),
        "planning_step_count": critic_records._info_planning_step_count(info),
        "event_tags": list(tags),
        "recent_response": critic_records._recent_response_text(info),
    }

def build_offline_trajectory(
    describe_state,
    transitions: List[Dict[str, Any]],
    selected_indices: List[int],
    tags_by_index: Dict[int, List[str]],
    focus_records: Optional[Mapping[int, Dict[str, Any]]] = None,
) -> List[Tuple[Any, Any, float, Any, bool, int, int, str]]:
    trajectory: List[Tuple[Any, Any, float, Any, bool, int, int, str]] = []
    focus_records = focus_records or {}
    for index in selected_indices:
        transition = transitions[index]
        info = transition.get("info", {}) or {}
        focused = focus_records.get(index, {}) or {}
        state_artifacts = focused.get("state_artifacts") or transition.get(
            "state_artifacts", {}
        )
        next_state_artifacts = focused.get(
            "next_state_artifacts"
        ) or transition.get("next_state_artifacts", {})
        state_desc = (
            state_artifacts.get("text_desc")
            or describe_state(
                focused.get("state") or transition.get("state_world") or {}
            )
        )
        next_state_desc = (
            next_state_artifacts.get("text_desc")
            or describe_state(
                focused.get("next_state")
                or transition.get("next_state_world")
                or {}
            )
        )
        event_tags = tags_by_index.get(index, [])
        trajectory.append(
            (
                state_desc,
                _build_llm_action_summary(transition, event_tags),
                float(transition.get("reward_shaped", 0.0)),
                next_state_desc,
                bool(transition.get("done", False)),
                critic_records._info_planning_step_count(info),
                critic_records._info_sim_step_count(info),
                "|".join(event_tags),
            )
        )
    return trajectory

