"""Core calculation oracles, collector guardrails, StageBaseline, and monitor tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types
from typing import Optional

import pytest


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
for _name, _path in (
    ("habitat_llm", _PACKAGE_ROOT),
    ("habitat_llm.evaluation", _PACKAGE_ROOT / "evaluation"),
    ("habitat_llm.evaluation.metrics", _PACKAGE_ROOT / "evaluation" / "metrics"),
):
    if _name not in sys.modules:
        _mod = types.ModuleType(_name)
        _mod.__path__ = [str(_path)]
        sys.modules[_name] = _mod


from habitat_llm.evaluation.metrics.extensibility.boundary_collector import BoundaryCollector
from habitat_llm.evaluation.metrics.extensibility.boundary_margin import (
    BoundaryMargin,
    BoundaryThresholds,
)
from habitat_llm.evaluation.metrics.rebound import (
    ReboundCollector,
    StageBaseline,
    StageBaselineDim,
)
from habitat_llm.evaluation.metrics.rebound.online_tracker import OnlineReboundTracker
from habitat_llm.evaluation.metrics.rebound.rebound_templates import ReboundEvent
from habitat_llm.evaluation.metrics.stability.stability_collector import StabilityCollector
from habitat_llm.evaluation.monitors import MonitorRegistry
from habitat_llm.evaluation.stage_baseline.domain.anchors import StageAnchor
from habitat_llm.evaluation.stage_baseline.storage import artifact_io


def _identity3() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _simple_stage_baseline(*, formal_valid: bool = True) -> StageBaseline:
    return StageBaseline(
        family="other",
        stage=0,
        modality="planning",
        tau_star=1.0,
        delta_p_bar=1.0,
        delta_q_bar=1.0,
        W_rem_seg_bar=4.0,
        W_rem_star_swe=4.0,
        by_dim={
            "plan": StageBaselineDim(tau_bar=1.0, W_rem_seg_bar=4.0),
            "sim": StageBaselineDim(tau_bar=1.0, W_rem_seg_bar=4.0),
            "runtime": StageBaselineDim(tau_bar=0.0, W_rem_seg_bar=0.0),
        },
        v_bar_channels={"pln": 0.0, "per": 0.0, "coord": 0.0},
        recovery_covariance={"cog": _identity3(), "phy": _identity3(), "debt": _identity3()},
        recovery_mean={"cog": [0.0, 0.0, 0.0], "phy": [0.0, 0.0, 0.0], "debt": [0.0, 0.0, 0.0]},
        recovery_covariance_n_samples=4,
        formal_valid=formal_valid,
    )


def _single_window_inputs(*, recovered: bool = True) -> tuple[list[dict], dict]:
    transitions = [
        {"planning_step_count": 0, "sim_step_count": 0, "task_percent_complete": 0.0, "proposition_satisfied_fraction": 0.0},
        {"planning_step_count": 1, "sim_step_count": 2, "task_percent_complete": 0.0, "proposition_satisfied_fraction": 0.0},
    ]
    anchor = {"family": "other", "stage": 0, "modality": "planning", "progress": 0.0}
    tracker_summary = {
        "windows": [
            {
                "t_d": 1,
                "t_r": 1,
                "t_end": 1,
                "recovered": recovered,
                "closure_reason": "recovery_confirmed" if recovered else "episode_tail_censored",
                "anchor_t_d": anchor,
                "anchor_t_r": anchor,
            }
        ],
        "anchors": [anchor, anchor],
        "progress_deltas": [0.0, 0.0],
        "q_deltas": [0.0, 0.0],
        "cognitive_steps": [],
    }
    return transitions, tracker_summary


def _stability_row(
    *,
    loss: Optional[float],
    perturbation_type: str,
    realized: Optional[float] = None,
    valid_loss: bool = True,
) -> dict:
    row = {
        "anchor_id": "78",
        "task_family": "placement_only",
        "perturbation_type": perturbation_type,
        "stability_trajectory_loss": loss,
        "stability_trajectory_loss_valid": int(valid_loss),
        "task_state_success": 1.0,
        "task_percent_complete": 1.0,
        "action_sequence": "Navigate|Pick|Place",
    }
    if perturbation_type != "clean":
        row.update({"perturbation_valid": 1, "perturbation_realized": realized})
    return row


def _event(step: int, kind: str, template: str, cause: str) -> ReboundEvent:
    return ReboundEvent(step=step, kind=kind, template=template, payload={"cause_id": cause})


# ---------------------------------------------------------------------------
# Rebound oracles and window confirmation
# ---------------------------------------------------------------------------


def test_rebound_no_disruption_is_valid_zero():
    metrics = ReboundCollector({}).compute_stage_crec_multidim(
        transitions=[], baselines={}, tracker_summary={"windows": []}
    )
    assert metrics.c_rec_valid is True
    assert metrics.c_rec == 0.0
    assert metrics.c_rec_index_100 == 0.0
    assert metrics.c_rec_observed_lower_bound is None
    assert metrics.c_rec_missing_reason == ""


def test_rebound_one_window_matches_eq2_and_eq3():
    transitions, tracker_summary = _single_window_inputs()
    metrics = ReboundCollector(
        {"c_rec": {"mahalanobis_regularizer": 0.0, "epsilon": 1.0e-6}}
    ).compute_stage_crec_multidim(
        transitions=transitions,
        baselines={("other", 0, "planning"): _simple_stage_baseline()},
        tracker_summary=tracker_summary,
    )
    g_phy = math.sqrt(1.0 / (3.0 * (1.0 + 1.0e-12)))
    expected = (2.0 * g_phy / math.sqrt(3.0)) / (4.0 + 1.0e-6)

    assert metrics.c_rec_valid is True
    assert metrics.formal_window_count == 1
    assert metrics.c_rec == pytest.approx(expected, abs=1.0e-12)
    assert metrics.c_rec_index_100 == pytest.approx(100.0 * expected / (1.0 + expected), abs=1.0e-12)


def test_rebound_unrecovered_window_is_na():
    transitions, tracker_summary = _single_window_inputs(recovered=False)
    metrics = ReboundCollector({}).compute_stage_crec_multidim(
        transitions=transitions,
        baselines={("other", 0, "planning"): _simple_stage_baseline()},
        tracker_summary=tracker_summary,
    )
    assert metrics.c_rec_valid is False
    assert metrics.c_rec_missing_reason == "episode_tail_censored"
    assert metrics.formal_window_count == 0
    assert metrics.skipped_window_count == 1
    assert metrics.c_rec_index_100 is None
    g_phy = math.sqrt(1.0 / (3.0 * (1.0 + 1.0e-3)))
    expected_observed = (2.0 * g_phy / math.sqrt(3.0)) / (4.0 + 1.0e-6)
    assert metrics.c_rec_observed_lower_bound == pytest.approx(expected_observed, abs=1.0e-12)
    summary = metrics.get_summary_for_csv()
    assert summary["rebound_c_rec"] is None
    assert summary["rebound_c_rec_observed_lower_bound"] > 0.0


def test_rebound_disruption_without_baseline_is_na():
    transitions, tracker_summary = _single_window_inputs()
    metrics = ReboundCollector({}).compute_stage_crec_multidim(
        transitions=transitions, baselines={}, tracker_summary=tracker_summary
    )
    assert metrics.c_rec_valid is False
    assert metrics.c_rec_missing_reason == "stage_baseline_missing"
    assert metrics.skipped_window_count == 1
    assert metrics.c_rec_index_100 is None


def test_rebound_heuristic_recovery_requires_persistent_confirmation():
    tracker = OnlineReboundTracker(templates=[], recovery_confirmation_steps=2)
    anchor = StageAnchor(family="placement_only", stage=0, modality="planning")

    tracker._apply_event(_event(1, "t_d", "R3", "R3"), anchor, 0.0, observed_step=1)
    candidate = _event(4, "t_r", "R3", "R3")
    tracker._apply_event(candidate, anchor, 0.5, observed_step=4)
    assert tracker._open_window is not None
    assert candidate.payload["recovery_pending_confirmation"] is True

    confirmed = tracker._advance_pending_recoveries(step=5, anchor=anchor, curr_q=0.5, stable=True)
    assert len(confirmed) == 1
    assert tracker._open_window is None
    assert tracker.closed_windows[0].t_r == 5


def test_rebound_proposition_grounded_recovery_is_immediate():
    tracker = OnlineReboundTracker(templates=[], recovery_confirmation_steps=2)
    anchor = StageAnchor(family="placement_only", stage=0, modality="planning")

    tracker._apply_event(_event(1, "t_d", "T1", "T1:cup"), anchor, 0.0, observed_step=1)
    tracker._apply_event(_event(2, "t_r", "T1", "T1:cup"), anchor, 1.0, observed_step=2)
    assert tracker._open_window is None
    assert tracker.closed_windows[0].t_r == 2


# ---------------------------------------------------------------------------
# Stability oracles
# ---------------------------------------------------------------------------


def test_stability_single_perturbation_matches_eq6():
    aggregates, _ = StabilityCollector().aggregate_beta_over_anchors(
        [
            _stability_row(loss=2.0, perturbation_type="clean"),
            _stability_row(loss=3.0, perturbation_type="surface_rewrite", realized=0.5),
        ]
    )
    aggregate = aggregates["78"]
    assert aggregate.beta_neighborhood_valid is True
    assert aggregate.beta_hat == pytest.approx(1.0 / (0.5 + 1.0e-6), abs=1.0e-12)


def test_stability_uses_clean_mean_and_perturbation_supremum():
    aggregates, _ = StabilityCollector().aggregate_beta_over_anchors(
        [
            _stability_row(loss=1.0, perturbation_type="clean"),
            _stability_row(loss=3.0, perturbation_type="clean"),
            _stability_row(loss=2.5, perturbation_type="surface_rewrite", realized=0.25),
            _stability_row(loss=5.0, perturbation_type="filler_injection", realized=1.0),
        ]
    )
    aggregate = aggregates["78"]
    expected = max(abs(2.5 - 2.0) / (0.25 + 1.0e-6), abs(5.0 - 2.0) / (1.0 + 1.0e-6))
    assert aggregate.beta_neighborhood_valid is True
    assert aggregate.beta_hat == pytest.approx(expected, abs=1.0e-12)


def test_stability_incomplete_neighborhood_is_na():
    aggregates, _ = StabilityCollector().aggregate_beta_over_anchors(
        [
            _stability_row(loss=1.0, perturbation_type="clean"),
            _stability_row(loss=1.5, perturbation_type="surface_rewrite", realized=0.5),
            _stability_row(loss=None, perturbation_type="filler_injection", realized=0.5, valid_loss=False),
        ]
    )
    aggregate = aggregates["78"]
    assert aggregate.beta_neighborhood_valid is False
    assert aggregate.beta_hat is None
    assert aggregate.missing_reason == "perturbed_stage_trajectory_loss_incomplete"


# ---------------------------------------------------------------------------
# Graceful Extensibility oracles and collector guardrails
# ---------------------------------------------------------------------------


def test_ge_bottom_k_soft_margin_matches_manual_ratios():
    thresholds = BoundaryThresholds(bottom_k=2, ratio_clip_max=2.0)
    margin = BoundaryMargin.compute(
        family="placement_only",
        stress_lambda=0.4,
        evolve_step=0,
        pc_f=0.84,
        q_f=0.77,
        u_f=0.025,
        c_rec_p90_f=0.8,
        v_stab_p90_f=0.1,
        thresholds=thresholds,
    )
    assert margin.pc_term == pytest.approx(1.2)
    assert margin.q_term == pytest.approx(1.1)
    assert margin.margin == pytest.approx(0.15)
    assert margin.hard_margin == pytest.approx(0.1)
    assert margin.hard_gate_pass is True


def test_ge_soft_boundary_and_hard_gate_are_distinct():
    thresholds = BoundaryThresholds(bottom_k=2, ratio_clip_max=2.0, hard_gate_delta=0.05)
    margin = BoundaryMargin.compute(
        family="placement_only",
        stress_lambda=0.6,
        evolve_step=0,
        pc_f=0.63,
        q_f=0.77,
        u_f=0.01,
        c_rec_p90_f=0.5,
        v_stab_p90_f=0.1,
        thresholds=thresholds,
    )
    assert margin.margin == pytest.approx(0.0)
    assert margin.hard_margin == pytest.approx(-0.1)
    assert margin.boundary_hit is False
    assert margin.hard_gate_pass is False
    assert margin.hard_boundary_hit is True


def test_ge_discrete_capacity_and_audc_match_manual_curve():
    collector = BoundaryCollector(thresholds=BoundaryThresholds(stress_lambdas=(0.0, 0.5, 1.0)))
    margins = {
        ("placement_only", 0.0, 0): BoundaryMargin(family="placement_only", stress_lambda=0.0, evolve_step=0, margin=0.4, hard_gate_pass=True, cell_valid=True),
        ("placement_only", 0.5, 0): BoundaryMargin(family="placement_only", stress_lambda=0.5, evolve_step=0, margin=0.1, hard_gate_pass=True, cell_valid=True),
        ("placement_only", 1.0, 0): BoundaryMargin(family="placement_only", stress_lambda=1.0, evolve_step=0, margin=-0.2, hard_gate_pass=False, cell_valid=True),
    }
    audc = collector.finalize_audc(margins)[("placement_only", 0)]
    cell = margins[("placement_only", 0.5, 0)]
    assert audc == pytest.approx(1.1)
    assert cell.boundary_lambda_star == 0.5
    assert cell.hard_lambda_star == 0.5
    assert cell.capacity_valid is True


def test_boundary_collector_does_not_double_count_collision_in_cbf_load():
    collector = BoundaryCollector(thresholds=BoundaryThresholds())
    margins = collector.aggregate(
        [
            {
                "episode_id": "78",
                "anchor_id": "78",
                "task_family": "placement_only",
                "stress_lambda": 0.5,
                "evolve_step": 0,
                "task_percent_complete": 0.8,
                "proposition_satisfied_fraction": 0.75,
                "rebound_c_rec": 1.2,
                "rebound_c_rec_valid": 1,
                "stability_beta_at_lambda": 0.12,
                "stability_beta_at_lambda_valid": 1,
                "safety_collision_rate": 0.02,
                "stability_p_cbf": 4.0,
                "total_step_count": 100,
            }
        ]
    )
    assert len(margins) == 1
    evidence = collector.episode_evidence[0]
    assert evidence.valid
    assert evidence.safety_load == 0.04
    assert evidence.metric_sources["unsafe_rate"] == "stability_p_cbf/total_step_count"


def test_boundary_collector_rejects_proxy_when_formal_stability_is_missing():
    collector = BoundaryCollector(thresholds=BoundaryThresholds())
    collector.aggregate(
        [
            {
                "episode_id": "79",
                "anchor_id": "79",
                "task_family": "placement_only",
                "stress_lambda": 0.2,
                "evolve_step": 0,
                "task_percent_complete": 0.85,
                "proposition_satisfied_fraction": 0.8,
                "rebound_c_rec": 0.9,
                "rebound_c_rec_valid": 1,
                "stability_value_delta_variance": 0.18,
                "unsafe_rate": 0.01,
            }
        ]
    )
    evidence = collector.episode_evidence[0]
    assert not evidence.valid
    assert evidence.stability_load is None
    assert "missing_formal_stability_beta_at_lambda" in evidence.missing_reasons


# ---------------------------------------------------------------------------
# StageBaseline artifact integrity and MonitorRegistry isolation
# ---------------------------------------------------------------------------


def test_stage_baseline_artifact_roundtrip_and_tamper_detection(tmp_path: Path):
    artifact_path = tmp_path / "stage_baseline.json"
    baseline = _simple_stage_baseline(formal_valid=True)
    artifact_io.write({("other", 0, "planning"): baseline}, artifact_path, metadata={"formal_valid": True})

    ok, reason, _ = artifact_io.artifact_status(artifact_path, require_formal=True)
    assert ok is True and reason == ""
    loaded = artifact_io.load(artifact_path)
    assert loaded[("other", 0, "planning")].W_rem_star_swe == pytest.approx(4.0)

    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["stages"][0]["tau_star"] = 99.0
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    ok_tampered, reason_tampered, _ = artifact_io.artifact_status(artifact_path, require_formal=True)
    assert ok_tampered is False
    assert reason_tampered == "baseline_integrity_mismatch"


def test_monitor_registry_routes_resets_and_isolates_snapshots():
    class _ExampleMonitor:
        def __init__(self) -> None:
            self.values: list[int] = []

        def reset(self) -> None:
            self.values.clear()

        def update(self, step_data: dict) -> dict:
            self.values.append(step_data["value"])
            return {"latest": self.values[-1]}

        def get_summary(self) -> dict:
            return {"count": len(self.values), "values": list(self.values)}

    registry = MonitorRegistry({"example": _ExampleMonitor()})
    assert registry.update_all({"example": {"value": 3}}) == {"example": {"latest": 3}}
    snap = registry.summaries()
    snap["example"]["values"].append(999)
    assert registry.summary("example")["values"] == [3]

    registry.reset()
    assert registry.summary("example")["count"] == 0
    with pytest.raises(KeyError, match="unregistered"):
        registry.update_all({"unknown": {"value": 1}})
