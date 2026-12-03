"""Rollout row normalization, merging and critic export discovery."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
import json
import logging
import math

from habitat_llm.evaluation.recording.reader import (load_full_stability_export)
from habitat_llm.evaluation.perturbation import (
    PerturbationSpec,
    derive_run_seed,
    spec_artifact_key,
)
from habitat_llm.evaluation.exports.tables import read_csv_rows

from habitat_llm.evaluation.exports.tables import (write_csv_rows)
from .configuration import spec_output_dir

logger = logging.getLogger(__name__)
_EPISODE_FAMILY_CACHE: Dict[str, Dict[str, str]] = {}


def index_critic_exports(spec_dir: Path) -> Dict[str, str]:
    """Map episode id to its critic export inside one perturbation run."""

    index: Dict[str, str] = {}
    export_paths = [
        *spec_dir.rglob("critic_export-episode_*.json"),
        *spec_dir.rglob("critic_export-episode_*.jsonl"),
    ]
    for path in sorted(export_paths):
        episode_id = ""
        try:
            with open(path, "r", encoding="utf-8") as handle:
                first_char = handle.read(1)
                handle.seek(0)
                if first_char == "{":
                    payload = json.load(handle)
                    if isinstance(payload, Mapping):
                        episode_id = str(payload.get("episode_id") or "")
        except (OSError, json.JSONDecodeError):
            continue
        if episode_id:
            index[episode_id] = str(path.resolve())
    return index


def merge_spec_csvs(
    specs: Sequence[PerturbationSpec],
    per_spec_csvs: Sequence[Path],
    output_path: Path,
    *,
    experiment_seed: int = 47668090,
    row_metadata: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if len(specs) != len(per_spec_csvs):
        raise ValueError(
            "Each perturbation spec must have exactly one per-spec CSV: "
            f"specs={len(specs)}, csvs={len(per_spec_csvs)}"
        )
    merged_rows: List[Dict[str, Any]] = []
    metadata = dict(row_metadata or {})
    has_episode_alignment = "_stage_baseline_episode_ids" in metadata
    supported_episode_ids = {
        str(value) for value in metadata.pop("_stage_baseline_episode_ids", ())
    }
    for spec, csv_path in zip(specs, per_spec_csvs):
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Per-spec CSV is missing for {spec_artifact_key(spec)}: {csv_path}"
            )
        for row in read_csv_rows(csv_path):
            row = dict(row)
            row["perturbation_type"] = spec.kind
            row["perturbation_seed"] = spec.seed
            row["perturbation_intensity"] = spec.intensity
            row["perturbation_requested"] = spec.intensity
            stress_family = str(
                spec.extras.get("stress_family") or spec.kind or "clean"
            )
            variant = str(spec.extras.get("variant") or "")
            row.setdefault("perturbation_stress_family", stress_family)
            row.setdefault("stress_family", stress_family)
            row.setdefault("perturbation_variant", variant)
            row.setdefault(
                "perturbation_level_index",
                0 if spec.is_clean else int(round(5.0 * spec.intensity)),
            )
            row.setdefault(
                "perturbation_complete_unit_count",
                0 if spec.is_clean else "",
            )
            row.setdefault(
                "perturbation_text_dose",
                0.0 if spec.is_clean else "",
            )
            row.setdefault(
                "perturbation_alignment_valid",
                bool(spec.is_clean),
            )
            row.setdefault(
                "perturbation_bank_path",
                str(spec.extras.get("bank_path") or ""),
            )
            row["run_seed"] = derive_run_seed(experiment_seed, spec.seed)
            if row.get("perturbation_realized") in (None, ""):
                row["perturbation_realized"] = 0.0 if spec.is_clean else ""
            if row.get("perturbation_stress_realized") in (None, ""):
                row["perturbation_stress_realized"] = row.get(
                    "perturbation_realized", 0.0 if spec.is_clean else ""
                )
            if row.get("perturbation_valid") in (None, ""):
                row["perturbation_valid"] = bool(spec.is_clean)
            if row.get("perturbation_reason") in (None, ""):
                row["perturbation_reason"] = (
                    "clean_noop"
                    if spec.is_clean
                    else "missing_runtime_perturbation_audit"
                )
            if row.get("perturbation_components") in (None, ""):
                row["perturbation_components"] = "{}"
            row.setdefault("anchor_id", row.get("episode_id", "unknown"))
            for key, value in metadata.items():
                if key in {"reward_shaper_valid", "critic_lifecycle_valid"}:
                    parent_valid = (
                        str(value).strip().lower()
                        in {"1", "1.0", "true", "yes"}
                    )
                    if not parent_valid:
                        row[key] = False
                        continue
                    if row.get(key) not in (None, ""):
                        continue
                elif key in {
                    "judge_model",
                    "state_encoder_id",
                    "value_checkpoint_id",
                } and row.get(key) not in (None, ""):
                    continue
                row[key] = value
            if has_episode_alignment:
                episode_id = str(row.get("episode_id") or "")
                episode_match = episode_id in supported_episode_ids
                row["stage_baseline_episode_id"] = (
                    episode_id if episode_match else ""
                )
                row["stage_baseline_episode_match"] = episode_match
            merged_rows.append(row)
    if not merged_rows:
        raise RuntimeError(
            "No episode rows were available for the merged resilience CSV; "
            f"refusing to leave a stale artifact at {output_path}"
        )
    write_csv_rows(output_path, merged_rows)
    return merged_rows


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _optional_float(value: Any) -> Optional[float]:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _load_episode_family_map(dataset_path: Optional[str]) -> Dict[str, str]:
    if not dataset_path:
        return {}
    dataset_key = str(Path(dataset_path))
    if dataset_key in _EPISODE_FAMILY_CACHE:
        return dict(_EPISODE_FAMILY_CACHE[dataset_key])

    try:
        from habitat_llm.evaluation.contracts.tasks import (infer_task_family)
        from habitat_llm.evaluation.recording.dataset import (load_dataset_episodes)

        family_map: Dict[str, str] = {}
        for episode in load_dataset_episodes(dataset_key):
            episode_id = str(episode.get("episode_id", ""))
            if not episode_id:
                continue
            family_map[episode_id] = infer_task_family(episode)
        _EPISODE_FAMILY_CACHE[dataset_key] = dict(family_map)
        return family_map
    except Exception as exc:
        logger.warning(
            "Failed to infer task family from dataset `%s`: %s",
            dataset_path,
            exc,
        )
        return {}


def normalize_rollout_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    clean_tag: str = "clean",
    dataset_path: Optional[str] = None,
    default_evolve_step: int = 0,
    legacy_compatibility: bool = False,
) -> List[Dict[str, Any]]:
    family_map = _load_episode_family_map(dataset_path)
    normalized: List[Dict[str, Any]] = []

    for row in raw_rows:
        # Normalization is a reporting boundary; do not mutate runtime/source
        # evidence supplied by callers while adding compatibility fields.
        materialized = dict(row)
        episode_id = str(
            materialized.get("episode_id")
            or materialized.get("anchor_id")
            or "unknown"
        )
        materialized["episode_id"] = episode_id
        materialized.setdefault("anchor_id", episode_id)

        perturbation_type = str(materialized.get("perturbation_type") or clean_tag)
        materialized["perturbation_type"] = perturbation_type
        is_clean = perturbation_type.strip().lower() in {
            "",
            str(clean_tag).lower(),
            "clean",
            "baseline",
        }

        if not materialized.get("task_family"):
            materialized["task_family"] = family_map.get(episode_id, "other")

        task_percent_complete = _optional_float(
            materialized.get("task_percent_complete")
        )
        task_state_success = _optional_float(
            materialized.get("task_state_success")
        )
        materialized["task_percent_complete"] = (
            0.0
            if legacy_compatibility and task_percent_complete is None
            else "" if task_percent_complete is None else task_percent_complete
        )
        materialized["task_state_success"] = (
            0.0
            if legacy_compatibility and task_state_success is None
            else "" if task_state_success is None else task_state_success
        )
        total_step_count = materialized.get("total_step_count")
        if total_step_count in (None, ""):
            total_step_count = materialized.get("sim_step_count")
        if total_step_count in (None, ""):
            materialized["total_step_count"] = 0 if legacy_compatibility else ""
        else:
            try:
                materialized["total_step_count"] = int(total_step_count)
            except (TypeError, ValueError):
                materialized["total_step_count"] = (
                    0 if legacy_compatibility else ""
                )

        q_value = materialized.get("proposition_satisfied_fraction")
        if q_value in (None, "") and legacy_compatibility:
            # Older episode CSVs did not always preserve the proposition
            # fraction explicitly. Fall back to the already-exported completion
            # ratio only in explicitly requested legacy-reporting mode.
            materialized["proposition_satisfied_fraction"] = _safe_float(
                materialized.get("task_percent_complete"),
                0.0,
            )
            materialized.setdefault(
                "proposition_satisfied_fraction_source",
                "task_percent_complete_fallback",
            )
        elif q_value in (None, ""):
            materialized["proposition_satisfied_fraction"] = ""
            materialized["proposition_satisfied_fraction_source"] = "missing"
        else:
            parsed_q = _optional_float(q_value)
            materialized["proposition_satisfied_fraction"] = (
                "" if parsed_q is None else parsed_q
            )

        missing_outcomes = []
        if task_percent_complete is None:
            missing_outcomes.append("task_percent_complete")
        if task_state_success is None:
            missing_outcomes.append("task_state_success")
        if _optional_float(materialized["proposition_satisfied_fraction"]) is None:
            missing_outcomes.append("proposition_satisfied_fraction")
        materialized["task_outcome_valid"] = not missing_outcomes
        materialized["task_outcome_missing_reason"] = (
            "" if not missing_outcomes else "missing:" + ",".join(missing_outcomes)
        )

        stress_lambda = materialized.get("stress_lambda")
        if stress_lambda in (None, ""):
            stress_lambda = materialized.get("ge_stress_lambda")
        if stress_lambda in (None, ""):
            stress_lambda = 0.0 if is_clean else _safe_float(
                materialized.get("perturbation_intensity"),
                0.0,
            )
        materialized["stress_lambda"] = _safe_float(stress_lambda, 0.0)
        materialized["ge_stress_lambda"] = materialized["stress_lambda"]

        requested_stress = materialized.get("perturbation_requested")
        if requested_stress in (None, ""):
            requested_stress = materialized["stress_lambda"]
        materialized["stress_requested"] = _safe_float(
            requested_stress,
            0.0,
        )
        # Frozen instruction/context stress exports a dedicated realized
        # coordinate and a final runtime alignment decision.  Prefer those
        # fields at the reporting boundary so the generic perturbation audit
        # cannot silently replace the formal six-level contract.
        realized_stress_raw = materialized.get("perturbation_stress_realized")
        if realized_stress_raw in (None, ""):
            realized_stress_raw = materialized.get("perturbation_realized")
        realized_stress = _optional_float(realized_stress_raw)
        audit_valid_raw = materialized.get("perturbation_alignment_valid")
        if audit_valid_raw in (None, ""):
            audit_valid_raw = materialized.get("perturbation_valid")
        audit_flag_present = audit_valid_raw not in (None, "")
        audit_valid = str(audit_valid_raw).strip().lower() in {
            "1",
            "1.0",
            "true",
            "yes",
        }
        if is_clean:
            materialized["stress_realized"] = 0.0
            materialized["stress_valid"] = True
            materialized["stress_invalid_reason"] = ""
        elif not audit_flag_present:
            materialized["stress_realized"] = (
                "" if realized_stress is None else realized_stress
            )
            materialized["stress_valid"] = False
            materialized["stress_invalid_reason"] = (
                "missing_runtime_perturbation_audit"
            )
            materialized["stress_validation_source"] = (
                "fail_closed_missing_perturbation_valid"
            )
        elif not audit_valid:
            materialized["stress_realized"] = (
                "" if realized_stress is None else realized_stress
            )
            materialized["stress_valid"] = False
            materialized["stress_invalid_reason"] = str(
                materialized.get("perturbation_reason")
                or "runtime_perturbation_audit_invalid"
            )
        elif (
            realized_stress is None
            or not math.isfinite(realized_stress)
            or realized_stress <= 0.0
            or realized_stress > 1.0
        ):
            materialized["stress_realized"] = (
                "" if realized_stress is None else realized_stress
            )
            materialized["stress_valid"] = False
            materialized["stress_invalid_reason"] = (
                "out_of_range_realized_perturbation_dose"
                if realized_stress is not None
                and (not math.isfinite(realized_stress) or realized_stress > 1.0)
                else "missing_or_nonpositive_realized_stress"
            )
        else:
            materialized["stress_realized"] = realized_stress
            materialized["stress_valid"] = True
            materialized["stress_invalid_reason"] = ""
        materialized["stress_text_dose"] = materialized.get(
            "perturbation_text_dose",
            materialized.get("stress_text_dose", ""),
        )
        materialized["stress_alignment_valid"] = bool(
            materialized.get("stress_valid", False)
        )

        evolve_step = materialized.get("evolve_step")
        if evolve_step in (None, ""):
            evolve_step = materialized.get("ge_evolve_step_e")
        evolve_step = _safe_int(evolve_step, default_evolve_step)
        materialized["evolve_step"] = evolve_step
        materialized["ge_evolve_step_e"] = evolve_step

        c_rec_value = _optional_float(
            materialized.get("rebound_c_rec", materialized.get("c_rec"))
        )
        if c_rec_value is None:
            materialized.setdefault("rebound_c_rec", "")
            materialized.setdefault("rebound_c_rec_valid", 0)
            materialized.setdefault(
                "rebound_c_rec_missing_reason",
                "missing_rebound_c_rec",
            )
        else:
            materialized["rebound_c_rec"] = c_rec_value
            if "rebound_c_rec_valid" not in materialized and legacy_compatibility:
                baseline_loaded = _optional_float(materialized.get("rebound_baseline_loaded"))
                if baseline_loaded is not None and baseline_loaded < 1.0:
                    materialized["rebound_c_rec_valid"] = 0
                    materialized.setdefault(
                        "rebound_c_rec_missing_reason",
                        "stage_baseline_missing",
                    )
                else:
                    materialized["rebound_c_rec_valid"] = 1
            elif "rebound_c_rec_valid" not in materialized:
                materialized["rebound_c_rec_valid"] = 0
                materialized.setdefault(
                    "rebound_c_rec_missing_reason",
                    "missing_rebound_c_rec_validity",
                )

        stability_proxy = _optional_float(
            materialized.get(
                "stability_value_delta_variance",
                materialized.get("value_delta_variance"),
            )
        )
        if stability_proxy is None:
            materialized.setdefault("stability_value_delta_variance", "")
        else:
            materialized["stability_value_delta_variance"] = stability_proxy

        p_cbf = _optional_float(materialized.get("stability_p_cbf"))
        if p_cbf is None:
            materialized.setdefault("stability_p_cbf", "")
        else:
            materialized["stability_p_cbf"] = p_cbf

        collision_rate = _optional_float(
            materialized.get(
                "safety_collision_rate",
                materialized.get("collision_rate"),
            )
        )
        if collision_rate is None:
            materialized.setdefault("safety_collision_rate", "")
        else:
            materialized["safety_collision_rate"] = collision_rate

        safety_score = _optional_float(materialized.get("safety_score"))
        if safety_score is None:
            materialized.setdefault("safety_score", "")
        else:
            materialized["safety_score"] = safety_score

        unsafe_rate = _optional_float(materialized.get("unsafe_rate"))
        if unsafe_rate is None:
            materialized.setdefault("unsafe_rate", "")
        else:
            materialized["unsafe_rate"] = unsafe_rate

        if materialized.get("safety_valid") in (None, ""):
            materialized.setdefault("safety_valid", "")
            materialized.setdefault("safety_scope", "")
            materialized.setdefault(
                "safety_missing_reason", "missing_safety_validity"
            )

        normalized_cbf_penalty_rate = _optional_float(
            materialized.get("normalized_cbf_penalty_rate")
        )
        if normalized_cbf_penalty_rate is None:
            normalized_total_steps = _optional_float(
                materialized.get("total_step_count")
            )
            if (
                p_cbf is not None
                and normalized_total_steps is not None
                and normalized_total_steps > 0
            ):
                normalized_cbf_penalty_rate = float(
                    p_cbf / normalized_total_steps
                )
        if normalized_cbf_penalty_rate is None:
            materialized.setdefault("normalized_cbf_penalty_rate", "")
        else:
            materialized["normalized_cbf_penalty_rate"] = normalized_cbf_penalty_rate

        normalized.append(materialized)

    return normalized


def collect_critic_exports(
    specs: Sequence[PerturbationSpec],
    resilience_output_dir: Path,
) -> List[Path]:
    """Collect exports explicitly linked by the latest successful attempt.

    Each canonical per-spec CSV is replaced after a successful rollout and
    contains paths discovered inside that attempt's unique worker directory.
    The spec directory deliberately retains older attempts for auditing, so a
    recursive scan here could silently substitute historical evidence when the
    current attempt produced no critic export.
    """

    export_paths: List[Path] = []
    for spec in specs:
        csv_path = spec_output_dir(resilience_output_dir, spec) / "episode_metrics.csv"
        if not csv_path.is_file():
            continue
        for row in read_csv_rows(csv_path):
            raw_path = str(row.get("critic_export_path") or "").strip()
            if not raw_path:
                continue
            export_path = Path(raw_path)
            if not export_path.is_absolute():
                export_path = csv_path.parent / export_path
            if export_path.is_file() and export_path.suffix.lower() in {
                ".json",
                ".jsonl",
                ".gz",
            }:
                export_paths.append(export_path)
    deduped = {str(path.resolve()): path for path in export_paths}
    return list(deduped.values())


def collect_critic_export_provenance(
    specs: Sequence[PerturbationSpec],
    resilience_output_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Map each current-attempt export to its immutable clean-spec identity."""

    provenance: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        for path in collect_critic_exports([spec], resilience_output_dir):
            record = {
                "seed": int(spec.seed),
                "spec_tag": spec.tag(),
                "spec_artifact_key": spec_artifact_key(spec),
            }
            export = load_full_stability_export(path)
            if export.valid:
                episode_ids = {
                    str(item.get("episode_id") or "") for item in export.records
                }
                episode_ids.discard("")
                if len(episode_ids) == 1:
                    record["episode_id"] = next(iter(episode_ids))
                if export.metadata.get("judge_model") not in (None, ""):
                    record["judge_model"] = str(export.metadata["judge_model"])
            provenance[str(path.resolve())] = record
    return provenance

