"""Publish Critic episode results as trajectory, focus, and LLM artifacts."""
from __future__ import annotations

import os
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from habitat_llm.evaluation.recording import (snapshots as critic_records)
from habitat_llm.evaluation.exports.io import write_json, write_jsonl
from habitat_llm.evaluation.contracts.outcome import (proposition_outcome_from_info)
from habitat_llm.evaluation.recording.trajectory import (CriticEpisodeResult, FocusSelection)

class CriticEpisodeExporter:
    def __init__(self, config):
        self.config = config
        self.selection = FocusSelection(config)
        self.analysis_export_enabled = bool(
            self.config.get("analysis_export_enabled", False)
        )
        self.analysis_export_include_world_state = bool(
            self.config.get("analysis_export_include_world_state", True)
        )
        self.analysis_export_world_state_mode = str(
            self.config.get(
                "analysis_export_world_state_mode",
                "full" if self.analysis_export_include_world_state else "none",
            )
        ).lower()
        if self.analysis_export_world_state_mode not in {"full", "compact", "none"}:
            self.analysis_export_world_state_mode = (
                "full" if self.analysis_export_include_world_state else "none"
            )
        self.analysis_export_info_mode = str(
            self.config.get("analysis_export_info_mode", "compact")
        ).lower()
        if self.analysis_export_info_mode not in {"full", "compact", "none"}:
            self.analysis_export_info_mode = "compact"
        self.analysis_export_record_mode = str(
            self.config.get("analysis_export_record_mode", "state_and_next")
        ).lower()
        if self.analysis_export_record_mode not in {"state_and_next", "state_only"}:
            self.analysis_export_record_mode = "state_and_next"
        self.analysis_export_include_text_embedding = bool(
            self.config.get("analysis_export_include_text_embedding", True)
        )
        self.analysis_export_include_reward_fields = bool(
            self.config.get("analysis_export_include_reward_fields", False)
        )
        self.analysis_export_minimal_schema = bool(
            self.config.get("analysis_export_minimal_schema", True)
        )
        self.analysis_export_include_task_context = bool(
            self.config.get("analysis_export_include_task_context", True)
        )
        self.analysis_export_include_text_desc = bool(
            self.config.get(
                "analysis_export_include_text_desc",
                not self.analysis_export_minimal_schema,
            )
        )
        self.analysis_export_include_text_segments = bool(
            self.config.get(
                "analysis_export_include_text_segments",
                not self.analysis_export_minimal_schema,
            )
        )
        self.analysis_export_include_category_presence = bool(
            self.config.get(
                "analysis_export_include_category_presence",
                not self.analysis_export_minimal_schema,
            )
        )
        self.analysis_export_include_feature_schema_per_record = bool(
            self.config.get(
                "analysis_export_include_feature_schema_per_record",
                not self.analysis_export_minimal_schema,
            )
        )
        self.analysis_export_include_next_value_features = bool(
            self.config.get(
                "analysis_export_include_next_value_features",
                not self.analysis_export_minimal_schema,
            )
        )
        self.analysis_export_size_target = str(
            self.config.get("analysis_export_size_target", "compact-step-audit")
        )
        self.analysis_export_schema_version = int(
            self.config.get("analysis_export_schema_version", 4)
        )

        self.analysis_export_full_trajectory = bool(
            self.config.get("analysis_export_full_trajectory", False)
        )

        self.analysis_save_dir = self.config.get("analysis_save_dir", "./analyses")
        self.analysis_export_dir = self.config.get("analysis_export_dir")
        self.runner_output_dir = self.config.get("runner_output_dir")
        self.analysis_focus_export_enabled = bool(
            self.config.get(
                "analysis_focus_export_enabled",
                self.analysis_export_enabled,
            )
        )
        self.analysis_focus_dir = self.config.get("analysis_focus_dir")
        if not self.analysis_export_dir:
            self.analysis_export_dir = os.path.join(
                self.analysis_save_dir, "critic_exports"
            )
        if not self.analysis_focus_dir:
            focus_root = self.runner_output_dir or self._resolve_export_output_dir()
            self.analysis_focus_dir = os.path.join(focus_root, "analyze")

    def _resolve_export_output_dir(self) -> str:
        if self.runner_output_dir:
            return self.runner_output_dir

        analysis_dir = os.path.normpath(self.analysis_save_dir)
        if os.path.basename(analysis_dir) == "analyses":
            return os.path.dirname(analysis_dir)

        export_dir = os.path.normpath(self.analysis_export_dir)
        if os.path.basename(export_dir) == "critic_exports":
            analyses_dir = os.path.dirname(export_dir)
            if os.path.basename(analyses_dir) == "analyses":
                return os.path.dirname(analyses_dir)
            return analyses_dir

        return os.path.dirname(analysis_dir)

    def _analysis_export_manifest(self, result, focus_path=None) -> Dict[str, Any]:
        return {
            "export_schema_version": self.analysis_export_schema_version,
            "export_size_target": self.analysis_export_size_target,
            "focus_mode": self.selection.focus_mode,
            "record_mode": self.analysis_export_record_mode,
            "info_mode": self.analysis_export_info_mode,
            "world_state_mode": self.analysis_export_world_state_mode,
            "include_world_state": self.analysis_export_include_world_state,
            "include_task_context": self.analysis_export_include_task_context,
            "include_reward_fields": self.analysis_export_include_reward_fields,
            "include_text_embedding": self.analysis_export_include_text_embedding,
            "include_text_desc": self.analysis_export_include_text_desc,
            "include_text_segments": self.analysis_export_include_text_segments,
            "include_category_presence": self.analysis_export_include_category_presence,
            "include_feature_schema_per_record": (
                self.analysis_export_include_feature_schema_per_record
            ),
            "include_next_value_features": (
                self.analysis_export_include_next_value_features
            ),
            "minimal_schema": self.analysis_export_minimal_schema,
            "action_history_keep_last": 1,
            "replan_pre_sim_steps": self.selection.pre_sim_steps,
            "replan_post_sim_steps": self.selection.post_sim_steps,
            "keep_first_last": self.selection.keep_first_last,
            "keep_progress_transitions": self.selection.keep_progress_transitions,
            "keep_response_transitions": self.selection.keep_response_transitions,
            "keep_success_transition": self.selection.keep_success_transition,
            "keep_td_error_topk": self.selection.keep_td_error_topk,
            "max_selected_transitions": self.selection.max_selected_transitions,
            "full_stability_trajectory": self.analysis_export_full_trajectory,
            "full_trajectory_storage": "compact_numeric_in_memory",
            "focused_state_storage": "jsonl",
            "focused_state_path": focus_path,
            "critic_phase": result.metadata.get("critic_phase"),
            "judge_model": result.metadata.get("judge_model"),
            "state_encoder_id": result.metadata.get("state_encoder_id"),
            "value_checkpoint_id": result.metadata.get("value_checkpoint_id"),
            "reward_shaper_valid": bool(result.metadata.get("reward_shaper_valid")),
            "critic_lifecycle_valid": bool(result.metadata.get("critic_lifecycle_valid")),
            "record_field_whitelist": [
                "episode_id",
                "transition_index",
                "step_count",
                "sim_step_count",
                "loop_step_count",
                "planning_step_count",
                "task_family",
                "state_kind",
                "planning_transition",
                "analysis_tags",
                "world_state_hash",
                "task_context_hash",
                "text_desc_hash",
                "semantic_text_hash",
                "numerical_features",
                "state_vector",
                "value_features",
                "predicted_value",
                "next_predicted_value",
                "done",
                "task_percent_complete",
                "task_state_success",
                "proposition_satisfied_fraction",
                "gae_advantage",
                "return_target",
                "td_error",
                "task_context",
                "info_snapshot",
            ],
        }

    def _build_export_record(
        self,
        transition_index: int,
        state_kind: str,
        task_family: str,
        predicted_value: Optional[float],
        reward_env: Optional[float],
        reward_shaped: Optional[float],
        done: bool,
        info: Dict[str, Any],
        artifacts: Dict[str, Any],
        world_state: Any,
        value_features: Optional[np.ndarray] = None,
        gae_advantage: Optional[float] = None,
        return_target: Optional[float] = None,
        td_error: Optional[float] = None,
        next_predicted_value: Optional[float] = None,
        next_value_features: Optional[np.ndarray] = None,
        analysis_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        proposition_outcome = proposition_outcome_from_info(info)
        feature_names = artifacts.get("feature_names", [])
        export_world_state = critic_records.snapshot_world_state(world_state, self.analysis_export_world_state_mode)
        export_info = critic_records.snapshot_info(info, self.analysis_export_info_mode)
        task_context_snapshot = critic_records._extract_task_context_snapshot(world_state)
        sim_step_count = critic_records._info_sim_step_count(info)
        loop_step_count = critic_records._info_loop_step_count(info)
        planning_step_count = critic_records._info_planning_step_count(info)
        analysis_tags = list(analysis_tags or [])
        record = {
            "transition_index": transition_index,
            "episode_id": info.get("episode_id") if isinstance(info, dict) else None,
            "step_count": sim_step_count,
            "sim_step_count": sim_step_count,
            "loop_step_count": loop_step_count,
            "planning_step_count": planning_step_count,
            "state_kind": state_kind,
            "task_family": task_family,
            "planning_transition": bool("replan_anchor" in analysis_tags),
            "analysis_tags": analysis_tags,
            "world_state_hash": artifacts.get("world_state_hash"),
            "task_context_hash": artifacts.get("task_context_hash"),
            "text_desc_hash": artifacts.get("text_desc_hash"),
            "numerical_features": artifacts.get("numerical_features", []),
            "state_vector": artifacts.get("state_vector", []),
            "value_features": (
                value_features.tolist()
                if hasattr(value_features, "tolist")
                else (list(value_features) if value_features is not None else [])
            ),
            "predicted_value": predicted_value,
            "done": bool(done),
            "task_percent_complete": info.get("task_percent_complete", 0.0)
            if isinstance(info, dict)
            else 0.0,
            "task_state_success": info.get("task_state_success", 0.0)
            if isinstance(info, dict)
            else 0.0,
            "proposition_satisfied_fraction": (
                proposition_outcome.fraction
            ),
            "gae_advantage": gae_advantage,
            "return_target": return_target,
            "td_error": td_error,
            "semantic_text_hash": artifacts.get("semantic_text_hash"),
        }
        if self.analysis_export_include_reward_fields:
            record["reward_env"] = reward_env
            record["reward_shaped"] = reward_shaped
        if self.analysis_export_include_text_embedding:
            record["text_embedding"] = artifacts.get("text_embedding", [])
        if self.analysis_export_include_text_desc:
            record["text_desc"] = artifacts.get("text_desc")
        if self.analysis_export_include_text_segments:
            record["text_segments"] = artifacts.get("text_segments", [])
        if self.analysis_export_include_category_presence:
            record["category_presence"] = artifacts.get("category_presence", {})
        if self.analysis_export_include_feature_schema_per_record:
            record["feature_names"] = feature_names
            record["feature_categories"] = artifacts.get("feature_categories", [])
            record["input_variant"] = artifacts.get("input_variant")
            record["context_variant"] = artifacts.get("context_variant")
        if self.analysis_export_include_world_state and export_world_state is not None:
            record["world_state"] = export_world_state
        if self.analysis_export_include_task_context:
            if export_world_state is not None and export_world_state.get("task_context"):
                record["task_context"] = export_world_state.get("task_context", {})
            else:
                record["task_context"] = task_context_snapshot
        if export_info is not None:
            record["info_snapshot"] = export_info
        if next_predicted_value is not None:
            record["next_predicted_value"] = next_predicted_value
        if (
            self.analysis_export_include_next_value_features
            and next_value_features is not None
        ):
            record["next_value_features"] = (
                next_value_features.tolist()
                if hasattr(next_value_features, "tolist")
                else list(next_value_features)
            )
        return record

    def build_trajectory(self, result: CriticEpisodeResult, focus_path=None):
        transitions = result.recording.transitions
        values, next_values = result.values, result.next_values
        value_features, next_value_features = result.value_features, result.next_value_features
        advantages, returns = result.advantages, result.returns
        focus_records = result.recording.focus_records
        task_family = transitions[0].get("task_family", "other")
        td_errors = result.td_errors
        selected_indices, tags_by_index, selection_summary = self.selection.select(
            transitions,
            td_errors,
            include_full_trajectory=self.analysis_export_full_trajectory,
        )
        records: List[Dict[str, Any]] = []
        focus_records = focus_records or {}
        for index in selected_indices:
            transition = transitions[index]
            focused = focus_records.get(index, {}) or {}
            reward_env = float(transition["reward_env"])
            reward_shaped = float(transition["reward_shaped"])
            done = bool(transition["done"])
            td_error = float(td_errors[index])
            state_record = self._build_export_record(
                transition_index=index,
                state_kind="state",
                task_family=task_family,
                predicted_value=float(values[index]),
                reward_env=reward_env,
                reward_shaped=reward_shaped,
                done=done,
                info=transition["info"],
                artifacts=focused.get("state_artifacts")
                or transition["state_artifacts"],
                world_state=focused.get("state")
                or transition.get("state_world"),
                value_features=value_features[index],
                gae_advantage=float(advantages[index]),
                return_target=float(returns[index]),
                td_error=td_error,
                next_predicted_value=float(next_values[index]),
                next_value_features=next_value_features[index],
                analysis_tags=tags_by_index.get(index, []),
            )
            records.append(state_record)
            if self.analysis_export_record_mode == "state_and_next":
                records.append(
                    self._build_export_record(
                        transition_index=index,
                        state_kind="next_state",
                        task_family=task_family,
                        predicted_value=float(next_values[index]),
                        reward_env=reward_env,
                        reward_shaped=reward_shaped,
                        done=done,
                        info=transition["info"],
                        artifacts=focused.get("next_state_artifacts")
                        or transition["next_state_artifacts"],
                        world_state=focused.get("next_state")
                        or transition.get("next_state_world"),
                        value_features=next_value_features[index],
                        analysis_tags=tags_by_index.get(index, []),
                    )
                )

        export_data = {
            "episode_id": transitions[0]["info"].get("episode_id"),
            "episode_filename": transitions[0]["info"].get("episode_filename"),
            "task_family": task_family,
            "schema_version": self.analysis_export_schema_version,
            "inference_mode": result.metadata.get("inference_mode"),
            "state_encoder_input_variant": result.metadata.get("state_encoder_input_variant"),
            "state_encoder_context_variant": result.metadata.get("state_encoder_context_variant"),
            "analysis_export_world_state_mode": self.analysis_export_world_state_mode,
            "analysis_export_info_mode": self.analysis_export_info_mode,
            "analysis_export_record_mode": self.analysis_export_record_mode,
            "analysis_export_include_text_embedding": self.analysis_export_include_text_embedding,
            "analysis_export_minimal_schema": self.analysis_export_minimal_schema,
            "analysis_export_include_task_context": self.analysis_export_include_task_context,
            "analysis_export_size_target": self.analysis_export_size_target,
            "gamma": result.metadata.get("gamma"),
            "gae_lambda": result.metadata.get("gae_lambda"),
            "critic_phase": result.metadata.get("critic_phase"),
            "judge_model": result.metadata.get("judge_model"),
            "state_encoder_id": result.metadata.get("state_encoder_id"),
            "value_checkpoint_id": result.metadata.get("value_checkpoint_id"),
            "reward_shaper_valid": bool(result.metadata.get("reward_shaper_valid")),
            "critic_lifecycle_valid": bool(result.metadata.get("critic_lifecycle_valid")),
            "export_manifest": self._analysis_export_manifest(result, focus_path),
            "selection_summary": selection_summary,
            "focus_export_path": focus_path,
            "feature_schema": dict(result.recording.feature_schema),
            "records": records,
        }
        return export_data

    def export(self, result: CriticEpisodeResult) -> dict:
        transitions = result.recording.transitions
        if not transitions:
            return {}
        info = transitions[0]["info"]
        episode_id = critic_records._sanitize_analysis_name(info.get("episode_id"), "unknown")
        filename = critic_records._sanitize_analysis_name(info.get("episode_filename"), "episode")
        paths = {}
        if self.analysis_focus_export_enabled:
            path = Path(self.analysis_focus_dir) / f"critic_focus-episode_{episode_id}_{filename}.jsonl"
            _, tags, _ = self.selection.select(transitions, result.td_errors, include_full_trajectory=True)
            header = {"record_type": "manifest", "schema_version": 1,
                      "focus_mode": self.selection.focus_mode,
                      "replan_pre_sim_steps": self.selection.pre_sim_steps,
                      "replan_post_sim_steps": self.selection.post_sim_steps,
                      "episode_id": info.get("episode_id"),
                      "episode_filename": info.get("episode_filename"), **result.metadata}
            records = (
                self._focus_payload(record, tags.get(index, []))
                for index, record in sorted(result.recording.focus_records.items())
            )
            write_jsonl(path, chain([header], records))
            paths["last_focus_export_path"] = str(path)
        if self.analysis_export_enabled or any(t["info"].get("analysis_export_enabled") for t in transitions):
            path = Path(self.analysis_export_dir) / f"critic_export-episode_{episode_id}_{filename}.json"
            write_json(str(path), self.build_trajectory(result, paths.get("last_focus_export_path")))
            paths["last_export_path"] = str(path)
        if self.config.get("save_analyses", True) and result.offline_analysis:
            analysis = result.offline_analysis
            proc_id = critic_records._sanitize_analysis_name(analysis.get("proc_id"), "unknown")
            path = Path(self.analysis_save_dir) / f"analysis_ep{episode_id}_proc{proc_id}_{filename}.json"
            write_json(str(path), analysis)
            paths["last_llm_analysis"] = str(path)
        return paths

    def _focus_payload(self, record, tags):
        payload = {**record, "record_type": "focus_transition",
                   "analysis_tags": [tag for tag in tags if tag != "stability_trajectory"]}
        if not self.analysis_export_include_text_embedding:
            for key in ("state_artifacts", "next_state_artifacts"):
                payload[key] = {name: value for name, value in record[key].items()
                                if name != "text_embedding"}
        return payload
