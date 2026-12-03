"""Stability and boundary aggregation over normalized rollout evidence."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import json

from habitat_llm.evaluation.recording.reader import (load_full_stability_export)
from habitat_llm.evaluation.metrics.extensibility import (
    BoundaryCollector,
    BoundaryMargin,
    BoundaryThresholds,
)
from habitat_llm.evaluation.metrics.stability import BetaAggregate, StabilityCollector
from habitat_llm.evaluation.metrics.stability.row_augmentation import (
    augment_rows_with_beta_aggregates,
)
from habitat_llm.evaluation.metrics.stability.trajectory_loss import (
    compute_stage_trajectory_loss,
)
from habitat_llm.evaluation.metrics.statistical_baseline import (
    write_statistical_baselines,
)
from habitat_llm.evaluation.perturbation import STRESS_FAMILY
from habitat_llm.evaluation.stage_baseline import (
    StageBaselineEstimator,
    baseline_supported_episode_ids,
    normalize_judge_model,
)

from habitat_llm.evaluation.exports.tables import (write_csv_rows)
from habitat_llm.evaluation.experiments.calibration.baseline_identity import (_slugify)
from habitat_llm.evaluation.experiments.calibration.baseline_store import (
    resolve_runtime_baseline_root,
    resolve_statistics_baseline_root,
)
from habitat_llm.evaluation.experiments.rollout_artifacts import (normalize_rollout_rows)


def run_stability_aggregation(
    raw_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    cfg: Mapping[str, Any],
    *,
    baseline_path: Optional[Path] = None,
    dataset_path: Optional[str] = None,
    raw_output_path: Optional[Path] = None,
) -> Dict[str, BetaAggregate]:
    if not raw_rows:
        raise ValueError("Stability aggregation requires at least one rollout row")
    # Both the direct runner and Exp-Q suite must enter the shared pairing
    # logic with the same reporting aliases. The suite already normalizes its
    # rows; the direct runner reaches this function immediately after merging
    # worker CSVs and otherwise has only ``perturbation_intensity``.
    normalized_inputs = normalize_rollout_rows(
        raw_rows,
        clean_tag=str(
            (cfg.get("stage_baseline", {}) or {}).get("clean_tag", "clean")
        ),
        dataset_path=dataset_path,
    )
    for row, normalized in zip(raw_rows, normalized_inputs):
        row.update(normalized)
    statistics_dir = output_dir / "statistics"
    diagnostics_dir = output_dir / "diagnostics"
    statistics_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    strict = (cfg.get("stage_baseline", {}) or {}).get("alignment_scope") == "frozen_critic"
    expected_lineage: Dict[str, str] = {}
    supported_episode_ids: set[str] = set()
    baseline_available = baseline_path is None
    baseline_artifact_missing_reason = ""
    if baseline_path is not None:
        try:
            with open(baseline_path, "r", encoding="utf-8") as handle:
                baseline_payload = json.load(handle)
            baseline_metadata = dict(baseline_payload.get("metadata") or {})
            baseline_signature = dict(baseline_metadata.get("signature") or {})
            expected_lineage = {
                "stage_baseline_path": str(Path(baseline_path).resolve()),
                "judge_model": str(
                    baseline_metadata.get("judge_model")
                    or baseline_signature.get("judge_model")
                    or ""
                ),
            }
            if strict:
                valid, reason, _ = StageBaselineEstimator.artifact_status(baseline_path, require_formal=True)
                if not valid:
                    raise ValueError(f"Stability baseline validation failed: {reason}")
                expected_lineage.update({key: str(baseline_metadata.get(key) or "")
                                        for key in ("state_encoder_id", "value_checkpoint_id")})
            supported_episode_ids = set(
                baseline_supported_episode_ids(baseline_metadata)
            )
            baseline_available = bool(baseline_payload.get("stages"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            expected_lineage = {}
            baseline_available = False
            baseline_artifact_missing_reason = "stage_baseline_unreadable"
        baselines = StageBaselineEstimator.load(baseline_path)
        regularizer = float(
            (cfg.get("stability", {}) or {}).get(
                "mahalanobis_regularizer", 1.0e-3
            )
        )
        minimum_coverage = float(
            (cfg.get("stability", {}) or {}).get(
                "minimum_trajectory_coverage", 0.0
            )
        )
        result_cache: Dict[str, Dict[str, Any]] = {}
        for row in raw_rows:
            export_path = str(row.get("critic_export_path") or "")
            if not export_path:
                row.update(
                    {
                        "stability_trajectory_loss": "",
                        "stability_trajectory_loss_valid": 0,
                        "stability_trajectory_loss_steps": 0,
                        "stability_trajectory_loss_candidate_steps": 0,
                        "stability_trajectory_loss_coverage": 0.0,
                        "stability_trajectory_loss_minimum_coverage": (
                            minimum_coverage
                        ),
                        "stability_trajectory_loss_missing_reason": (
                            "critic_export_path_missing"
                        ),
                    }
                )
                continue
            if export_path not in result_cache:
                result_cache[export_path] = compute_stage_trajectory_loss(
                    Path(export_path),
                    baselines,
                    regularizer=regularizer,
                    minimum_coverage=minimum_coverage,
                ).to_row()
            row.update(result_cache[export_path])

    for raw_row in raw_rows:
        if not isinstance(raw_row, dict):
            continue
        if baseline_path is not None and not raw_row.get("stage_baseline_path"):
            raw_row["stage_baseline_path"] = str(Path(baseline_path).resolve())
        lineage_present = any(
            raw_row.get(key) not in (None, "")
            for key in (
                "stage_baseline_path",
                "judge_model",
            )
        )
        if not lineage_present and not expected_lineage:
            continue
        mismatched = [
            key
            for key, expected in expected_lineage.items()
            if key != "judge_model"
            and expected
            and str(raw_row.get(key) or "") != expected
        ]
        judge_mismatch = bool(
            expected_lineage.get("judge_model")
            and normalize_judge_model(raw_row.get("judge_model"))
            != normalize_judge_model(expected_lineage["judge_model"])
        )
        episode_id = str(raw_row.get("episode_id") or "")
        episode_mismatch = bool(
            baseline_path is not None and episode_id not in supported_episode_ids
        )
        export_episode_mismatch = False
        export_path = str(raw_row.get("critic_export_path") or "")
        if export_path:
            export = load_full_stability_export(Path(export_path))
            if export.valid:
                if strict:
                    for key in ("state_encoder_id", "value_checkpoint_id"):
                        if not expected_lineage.get(key) or export.metadata.get(key) != expected_lineage[key]:
                            mismatched.append("export_" + key)
                export_episode_ids = {
                    str(item.get("episode_id") or "") for item in export.records
                }
                export_episode_ids.discard("")
                export_episode_mismatch = export_episode_ids != {episode_id}
        if (
            not baseline_available
            or mismatched
            or judge_mismatch
            or episode_mismatch
            or export_episode_mismatch
        ):
            reason = (
                baseline_artifact_missing_reason or "stage_baseline_missing"
                if not baseline_available
                else (
                    "stage_baseline_judge_mismatch"
                    if judge_mismatch
                    else (
                        "stage_baseline_episode_mismatch"
                        if episode_mismatch
                        else (
                            "critic_export_episode_mismatch"
                            if export_episode_mismatch
                            else "mixed_baseline_lineage"
                        )
                    )
                )
            )
            raw_row.update(
                {
                    "stability_trajectory_loss": "",
                    "stability_trajectory_loss_valid": 0,
                    "stability_trajectory_loss_missing_reason": reason,
                    "stability_lineage_valid": 0,
                    "stability_lineage_missing_reason": reason,
                }
            )
        else:
            raw_row["stability_lineage_valid"] = 1
            raw_row["stability_lineage_missing_reason"] = ""

    beta_cfg = cfg.get("beta", {}) or {}
    alpha = float(beta_cfg.get("alpha", cfg.get("alpha", 0.5)))
    include_rebound = bool(
        beta_cfg.get(
            "include_rebound",
            cfg.get("include_rebound_in_stability", False),
        )
    )

    def _aggregate_bundle(rows: Sequence[Mapping[str, Any]]) -> Tuple[Any, ...]:
        active_collector = StabilityCollector(
            config=dict(cfg.get("stability", {}) or {})
        )
        active_aggregates, active_stats_rows = (
            active_collector.aggregate_beta_over_anchors(
                rows,
                alpha=alpha,
                include_rebound=include_rebound,
            )
        )
        active_perturbations, _ = active_collector.aggregate_beta_by_perturbation(
            rows,
            alpha=alpha,
            include_rebound=include_rebound,
        )
        active_stress, _ = active_collector.aggregate_beta_by_stress(
            rows,
            alpha=alpha,
            include_rebound=include_rebound,
        )
        active_stress_seed = active_collector.aggregate_beta_by_stress_seed(
            rows,
            alpha=alpha,
            include_rebound=include_rebound,
        )
        active_families = active_collector.aggregate_beta_by_family(
            active_aggregates
        )
        return (
            active_collector,
            active_aggregates,
            active_stats_rows,
            active_perturbations,
            active_stress,
            active_stress_seed,
            active_families,
        )

    (
        collector,
        aggregates,
        stats_rows,
        perturbation_aggregates,
        stress_aggregates,
        stress_seed_aggregates,
        family_aggregates,
    ) = _aggregate_bundle(raw_rows)

    # First materialize lambda-local beta so BoundaryCollector can evaluate the
    # complete formal GE contract (outcomes, safety, C_rec, lineage and beta).
    # Then re-fit Stability on exactly that same episode x seed support set.
    # This prevents a seed excluded from GE from remaining in the headline
    # Stability estimate.
    augment_rows_with_beta_aggregates(
        raw_rows,
        aggregates,
        perturbation_aggregates,
        family_aggregates,
        stress_aggregates,
        stress_seed_aggregates,
    )

    def _is_formal_stress_row(row: Mapping[str, Any]) -> bool:
        return bool(
            str(
                row.get("perturbation_stress_family")
                or row.get("stress_family")
                or ""
            ).strip().lower()
            == STRESS_FAMILY
            or row.get("perturbation_bank_path") not in (None, "")
        )

    formal_rows = [row for row in raw_rows if _is_formal_stress_row(row)]
    excluded_formal_rows: List[Mapping[str, Any]] = []
    if formal_rows:
        pairing_probe = BoundaryCollector(
            thresholds=BoundaryThresholds.from_mapping(
                dict(cfg.get("boundary_margin", {}) or {})
            )
        )
        pairing_probe.aggregate(raw_rows)

        def _evidence_pair_key(
            evidence: Any,
        ) -> Tuple[str, int, str, str, str, int]:
            return (
                str(evidence.episode_id),
                int(evidence.perturbation_seed),
                str(evidence.stress_family),
                normalize_judge_model(evidence.judge_model),
                str(evidence.family),
                int(evidence.evolve_step),
            )

        eligible_pairs = {
            _evidence_pair_key(evidence)
            for evidence in pairing_probe.episode_evidence
            if evidence.strict_stress_contract
            and evidence.paired_grid_eligible
            and evidence.valid
        }

        def _row_pair_key(
            row: Mapping[str, Any],
        ) -> Tuple[str, int, str, str, str, int]:
            try:
                seed = int(float(row.get("perturbation_seed", 0) or 0))
            except (TypeError, ValueError):
                seed = 0
            try:
                evolve_step = int(
                    float(
                        row.get(
                            "evolve_step",
                            row.get("ge_evolve_step_e", 0),
                        )
                        or 0
                    )
                )
            except (TypeError, ValueError):
                evolve_step = 0
            return (
                str(row.get("episode_id") or row.get("anchor_id") or "unknown"),
                seed,
                str(
                    row.get("perturbation_stress_family")
                    or row.get("stress_family")
                    or ""
                ),
                normalize_judge_model(row.get("judge_model")),
                str(row.get("task_family") or "other"),
                evolve_step,
            )

        shared_rows: List[Mapping[str, Any]] = []
        for row in raw_rows:
            if not _is_formal_stress_row(row):
                shared_rows.append(row)
                continue
            eligible = _row_pair_key(row) in eligible_pairs
            row["stability_shared_pair_eligible"] = int(eligible)
            row["stability_shared_pair_missing_reason"] = (
                "" if eligible else "excluded_from_shared_formal_pair_set"
            )
            if eligible:
                shared_rows.append(row)
            else:
                excluded_formal_rows.append(row)

        (
            collector,
            aggregates,
            stats_rows,
            perturbation_aggregates,
            stress_aggregates,
            stress_seed_aggregates,
            family_aggregates,
        ) = _aggregate_bundle(shared_rows)

        # Remove the provisional aggregate fields before materializing the
        # shared-P result. Per-rollout trajectory evidence remains untouched.
        for row in raw_rows:
            for key in list(row):
                if key.startswith("stability_beta_") or key in {
                    "stability_clean_ref_valid",
                    "stability_clean_ref_strategy",
                    "stability_n_clean_ref",
                }:
                    row.pop(key, None)

        augment_rows_with_beta_aggregates(
            raw_rows,
            aggregates,
            perturbation_aggregates,
            family_aggregates,
            stress_aggregates,
            stress_seed_aggregates,
        )
        for row in excluded_formal_rows:
            for key in list(row):
                if key.startswith("stability_beta_") or key in {
                    "stability_clean_ref_valid",
                    "stability_clean_ref_strategy",
                    "stability_n_clean_ref",
                }:
                    row.pop(key, None)
            row.update(
                {
                    "stability_beta_neighborhood": "",
                    "stability_beta_neighborhood_valid": 0,
                    "stability_beta_neighborhood_missing_reason": (
                        "excluded_from_shared_formal_pair_set"
                    ),
                    "stability_beta_at_lambda": "",
                    "stability_beta_at_lambda_valid": 0,
                    "stability_beta_at_lambda_missing_reason": (
                        "excluded_from_shared_formal_pair_set"
                    ),
                    "stability_beta_at_lambda_scope": "invalid",
                }
            )

    collector.write_beta_neighborhood_csv(
        aggregates, statistics_dir / "stability_beta_neighborhood.csv"
    )
    collector.write_beta_family_csv(
        family_aggregates,
        output_dir / "resilience_stability_summary.csv",
    )
    collector.write_beta_neighborhood_csv(
        perturbation_aggregates,
        diagnostics_dir / "stability_beta_by_perturbation.csv",
    )
    collector.write_beta_neighborhood_csv(
        stress_aggregates,
        diagnostics_dir / "stability_beta_by_stress.csv",
    )
    tests = collector.pairwise_family_tests(stats_rows, metric_key="beta_hat")
    with open(
        statistics_dir / "stability_beta_family_tests.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(tests, handle, indent=2)
    if raw_output_path is not None:
        write_csv_rows(raw_output_path, raw_rows)
    return aggregates


def run_boundary_aggregation(
    raw_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    cfg: Mapping[str, Any],
    *,
    dataset_path: Optional[str] = None,
    raw_output_path: Optional[Path] = None,
) -> Dict[Tuple[Any, ...], Any]:
    if not raw_rows:
        raise ValueError("Boundary aggregation requires at least one rollout row")
    if not all(
        "stability_beta_at_lambda" in row for row in raw_rows
    ):
        raise ValueError(
            "Boundary aggregation requires lambda-local Stability evidence; "
            "run_stability_aggregation on the same rows first."
        )
    statistics_dir = output_dir / "statistics"
    diagnostics_dir = output_dir / "diagnostics"
    normalized_rows = normalize_rollout_rows(
        raw_rows,
        clean_tag=str((cfg.get("stage_baseline", {}) or {}).get("clean_tag", "clean")),
        dataset_path=dataset_path,
    )
    thresholds = BoundaryThresholds.from_mapping(
        dict(cfg.get("boundary_margin", {}) or {})
    )
    collector = BoundaryCollector(thresholds=thresholds)
    margins = collector.aggregate(normalized_rows)

    judge_model = next(
        (
            str(row.get("judge_model"))
            for row in normalized_rows
            if row.get("judge_model")
        ),
        str((cfg.get("stage_baseline", {}) or {}).get("judge_model") or "unconfigured-judge"),
    )
    judge_base_url = next(
        (
            str(row.get("judge_base_url"))
            for row in normalized_rows
            if row.get("judge_base_url")
        ),
        "",
    )
    stage_baseline_cfg = cfg.get("stage_baseline", {}) or {}
    signature = {
        "judge_model": judge_model,
        "judge_model_slug": _slugify(
            judge_model, default="unconfigured-judge"
        ),
    }
    dataset_slug = _slugify(
        Path(str(dataset_path or "dataset")).stem,
        default="dataset",
    )
    persistent_runtime_evidence = (
        resolve_runtime_baseline_root(stage_baseline_cfg, signature)
        / "family_boundaries"
        / dataset_slug
        / (
            "ge_boundary_clean_evidence__"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + ".csv"
        )
    )
    clean_reference_rows = [
        row.to_diagnostic_dict()
        for row in collector.episode_evidence
        if row.valid
        and (
            collector._is_explicit_clean(row)
            or abs(float(row.stress_lambda)) <= 1.0e-12
        )
    ]
    write_persistent_copy = bool(
        stage_baseline_cfg.get("write_persistent_copy", True)
    )
    if clean_reference_rows and write_persistent_copy:
        write_csv_rows(persistent_runtime_evidence, clean_reference_rows)
    baseline_metadata = {
        "scope": "task_family",
        "metric": "ge_boundary",
        "judge_model": judge_model,
        "judge_base_url": judge_base_url,
        "dataset_path": str(dataset_path or ""),
        "runtime_evidence": "diagnostics/ge_boundary_episode_diagnostics.csv",
        "persistent_runtime_evidence": (
            str(persistent_runtime_evidence)
            if clean_reference_rows and write_persistent_copy
            else ""
        ),
    }
    write_statistical_baselines(
        collector.statistical_baselines,
        statistics_dir / "ge_boundary_baseline.json",
        metadata=baseline_metadata,
    )
    reference_rows = collector.statistical_baseline_rows()
    write_csv_rows(
        statistics_dir / "ge_boundary_reference_statistics.csv",
        reference_rows,
        empty_fieldnames=(
            "task_family",
            "reference_evolve_step",
            "judge_model",
            "judge_base_url",
            "scope",
            "reference_valid",
            "reference_missing_reason",
            "min_samples",
            "metric",
            "direction",
            "n",
            "mean",
            "std",
            "lower_quantile",
            "median",
            "upper_quantile",
            "quantile_alpha",
        ),
    )
    if collector.statistical_baselines:
        persistent_path = (
            resolve_statistics_baseline_root(stage_baseline_cfg, signature)
            / "family_boundaries"
            / dataset_slug
            / "ge_boundary_baseline_latest.json"
        )
        if write_persistent_copy:
            write_statistical_baselines(
                collector.statistical_baselines,
                persistent_path,
                metadata=baseline_metadata,
            )

    audc_map = collector.finalize_audc(margins) if margins else {}
    episode_rows = [row.to_dict() for row in collector.episode_evidence if row.valid]
    episode_diagnostic_rows = [
        row.to_diagnostic_dict() for row in collector.episode_evidence
    ]
    invalid_rows = list(collector.invalid_rows)
    episode_summary_fields = tuple(
        collector.episode_evidence[0].to_dict().keys()
    )
    episode_diagnostic_fields = tuple(
        collector.episode_evidence[0].to_diagnostic_dict().keys()
    )
    write_csv_rows(
        diagnostics_dir / "ge_boundary_episode_summary.csv",
        episode_rows,
        empty_fieldnames=episode_summary_fields,
    )
    write_csv_rows(
        diagnostics_dir / "ge_boundary_episode_diagnostics.csv",
        episode_diagnostic_rows,
        empty_fieldnames=episode_diagnostic_fields,
    )
    write_csv_rows(
        diagnostics_dir / "ge_boundary_invalid_rows.csv",
        invalid_rows,
        empty_fieldnames=episode_summary_fields,
    )

    cell_rows = [
        collector.margin_to_dict(margin) for margin in margins.values()
    ]
    cell_diagnostic_rows = [
        collector.margin_to_diagnostic_dict(margin)
        for margin in margins.values()
    ]
    margin_template = BoundaryMargin()
    write_csv_rows(
        statistics_dir / "ge_boundary_cells.csv",
        cell_rows,
        empty_fieldnames=tuple(collector.margin_to_dict(margin_template).keys()),
    )
    write_csv_rows(
        diagnostics_dir / "ge_boundary_cell_diagnostics.csv",
        cell_diagnostic_rows,
        empty_fieldnames=tuple(
            collector.margin_to_diagnostic_dict(margin_template).keys()
        ),
    )
    capacity_fields = (
        "judge_model",
        "task_family",
        "family",
        "stress_family",
        "stress_contract_formal",
        "evolve_step",
        "ge_boundary_lambda_star",
        "ge_hard_lambda_star",
        "ge_audc_f",
        "ge_audc_norm_f",
        "ge_valid_lambda_coverage",
        "ge_valid_cell_count",
        "ge_capacity_valid",
        "ge_capacity_missing_reason",
        "ge_max_degradation_rate",
        "ge_margin_drop_f",
        "ge_monotonicity_violations",
        "ge_monotonicity_violation",
        "ge_cliff_flag",
        "ge_cliff_lambda",
        "ge_coverage_warning",
        "ge_total_episode_seed_pairs",
        "ge_complete_episode_seed_pairs",
        "ge_episode_seed_pair_coverage",
    )
    capacity_diagnostic_fields = (
        *capacity_fields,
        "ge_missing_lambdas",
        "ge_first_failing_lambda",
        "ge_last_passing_lambda",
        "ge_first_hard_failing_lambda",
        "ge_last_hard_passing_lambda",
        "ge_expected_lambda_count",
        "ge_valid_lambda_count",
        "ge_cell_count",
    )
    write_csv_rows(
        output_dir / "resilience_boundary_capacity.csv",
        collector.capacity_rows,
        empty_fieldnames=capacity_fields,
    )
    write_csv_rows(
        diagnostics_dir / "ge_boundary_capacity_diagnostics.csv",
        collector.capacity_diagnostic_rows,
        empty_fieldnames=capacity_diagnostic_fields,
    )

    audc_rows = []
    for curve, audc in sorted(audc_map.items(), key=lambda item: str(item[0])):
        if len(curve) == 4:
            judge_model, family, stress_family, evolve_step = curve
        else:
            family, evolve_step = curve
            judge_model = "unconfigured-judge"
            stress_family = "legacy"
        capacity = next(
            (
                row
                for row in collector.capacity_rows
                if str(row.get("judge_model")) == str(judge_model)
                and str(row.get("task_family")) == str(family)
                and str(row.get("stress_family")) == str(stress_family)
                and int(row.get("evolve_step", 0) or 0) == int(evolve_step)
            ),
            {},
        )
        audc_rows.append(
            {
                "judge_model": judge_model,
                "task_family": family,
                "stress_family": stress_family,
                "evolve_step": evolve_step,
                "ge_audc_f": float(audc),
                "ge_audc_norm_f": capacity.get("ge_audc_norm_f", 0.0),
                "ge_boundary_lambda_star": capacity.get(
                    "ge_boundary_lambda_star", ""
                ),
                "ge_hard_lambda_star": capacity.get("ge_hard_lambda_star", ""),
                "ge_valid_lambda_coverage": capacity.get(
                    "ge_valid_lambda_coverage", 0.0
                ),
                "ge_margin_drop_f": capacity.get("ge_margin_drop_f", 0.0),
                "ge_monotonicity_violations": capacity.get(
                    "ge_monotonicity_violations", 0
                ),
                "ge_monotonicity_violation": capacity.get(
                    "ge_monotonicity_violation", 0
                ),
                "ge_max_degradation_rate": capacity.get(
                    "ge_max_degradation_rate", 0.0
                ),
                "ge_cliff_flag": capacity.get("ge_cliff_flag", 0),
            }
        )
    write_csv_rows(
        statistics_dir / "ge_boundary_curve_statistics.csv",
        audc_rows,
        empty_fieldnames=(
            "judge_model",
            "task_family",
            "stress_family",
            "evolve_step",
            "ge_audc_f",
            "ge_audc_norm_f",
            "ge_boundary_lambda_star",
            "ge_hard_lambda_star",
            "ge_valid_lambda_coverage",
            "ge_margin_drop_f",
            "ge_monotonicity_violations",
            "ge_monotonicity_violation",
            "ge_max_degradation_rate",
            "ge_cliff_flag",
        ),
    )

    margin_lookup: Dict[Tuple[Any, ...], Any] = {}
    for margin in margins.values():
        if bool(getattr(margin, "ge_formal_stress_contract", False)):
            key = (
                str(getattr(margin, "ge_judge_model", "unconfigured-judge")),
                margin.family,
                str(getattr(margin, "ge_stress_family", "unresolved_stress_family")),
                float(margin.stress_lambda),
                int(margin.evolve_step),
            )
        else:
            key = (
                margin.family,
                float(margin.stress_lambda),
                int(margin.evolve_step),
            )
        margin_lookup[key] = margin
    for row in normalized_rows:
        strict_stress_contract = bool(
            str(
                row.get("perturbation_stress_family")
                or row.get("stress_family")
                or ""
            ).strip().lower()
            == STRESS_FAMILY
            or row.get("perturbation_bank_path") not in (None, "")
        )
        if strict_stress_contract:
            key = (
                normalize_judge_model(
                    str(row.get("judge_model") or "unconfigured-judge")
                ),
                str(row.get("task_family", "other")),
                str(
                    row.get("perturbation_stress_family")
                    or row.get("stress_family")
                    or "unresolved_stress_family"
                ),
                float(row.get("stress_lambda", 0.0) or 0.0),
                int(row.get("evolve_step", 0) or 0),
            )
        else:
            key = (
                str(row.get("task_family", "other")),
                float(row.get("stress_lambda", 0.0) or 0.0),
                int(row.get("evolve_step", 0) or 0),
            )
        margin = margin_lookup.get(key)
        if margin is None:
            continue
        row.update(margin.get_summary_for_csv())

    if raw_output_path is not None:
        write_csv_rows(raw_output_path, normalized_rows)
    # Preserve the historical in-memory result contract, but only commit the
    # normalized/enriched rows after aggregation and artifact writes succeed.
    for source_row, normalized_row in zip(raw_rows, normalized_rows):
        if isinstance(source_row, dict):
            source_row.clear()
            source_row.update(normalized_row)
    return margins

