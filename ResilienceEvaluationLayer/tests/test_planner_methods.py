"""Consolidated tests for planner method lifecycle, reporting, and baseline methods."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import logging
import math
from pathlib import Path
import sys
import types
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import numpy as np
import pytest


_ROOT = Path(__file__).resolve().parents[1]


def _ensure_pkg(name: str, path: Path) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod
    return mod


for _pkg_name, _rel_path in (
    ("habitat_llm", ""),
    ("habitat_llm.planner", "planner"),
    ("habitat_llm.evaluation", "evaluation"),
    ("habitat_llm.evaluation.analysis", "evaluation/analysis"),
    ("habitat_llm.evaluation.analysis.methods", "evaluation/analysis/methods"),
):
    _ensure_pkg(_pkg_name, _ROOT / _rel_path)


def _load(name: str, rel_path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_temp(name: str, rel_path: str, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _source_class(rel_path: str, name: str, **symbols):
    tree = ast.parse((_ROOT / rel_path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "json": json,
        "math": math,
        "logger": logging.getLogger(__name__),
        **symbols,
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(_ROOT / rel_path), "exec"), namespace)
    return namespace[name]


LIFECYCLE = _load("pm_lifecycle_target", "planner/method_lifecycle.py")
REPORTING = _load("pm_reporting_target", "evaluation/analysis/methods/reporting.py")
SMART_LLM = _load("pm_smart_llm_target", "planner/smart_llm.py")
SAYCAN_LANG = _load("pm_saycan_lang", "planner/saycan/language_scores.py")
SAYCAN_SCORE = _load("pm_saycan_score", "planner/saycan/candidate_scorer.py")
SAYCAN_AFF = _load("pm_saycan_aff", "planner/saycan/affordance_model.py")
SAYCAN_INT = _load("pm_saycan_int", "planner/saycan/planner_integration.py")
INNER_INT = _load("pm_inner_int", "planner/inno_mono/planner_integration.py")
INNER_SUCC = _load("pm_inner_succ", "planner/inno_mono/success_detector.py")

from habitat_llm.evaluation.analysis.methods.clare import ContinualMetricsTracker
from habitat_llm.planner.clare.adapter_manager import AdapterManager, IMPLEMENTATION
from habitat_llm.planner.clare.evolution_trainer import CLAREEvolutionTrainer
from habitat_llm.planner.clare.reconstruction import ReconstructionModel
from habitat_llm.planner.clare.router import TaskRouter


# ---------------------------------------------------------------------------
# PlannerMethodLifecycle and unified method reporting
# ---------------------------------------------------------------------------


def test_lifecycle_callback_order_short_circuit_and_error_cause():
    calls = []
    result = ({0: "action"}, {"replanned": {0: True}}, False)

    def callback(name, value=None):
        def invoke(planner, *args):
            calls.append(name)
            return value

        return invoke

    dispatcher = LIFECYCLE.PlannerMethodLifecycle(
        object(),
        [
            LIFECYCLE.PlannerMethod("evolution", {"before_replan": callback("evolution")}),
            LIFECYCLE.PlannerMethod("rebound", {"before_replan": callback("rebound", result)}),
            LIFECYCLE.PlannerMethod("later", {"before_replan": callback("later")}),
        ],
    )
    assert dispatcher.emit("before_replan", "task", {}, {}, "") is result
    assert calls == ["evolution", "rebound"]

    failure = ImportError("dependency unavailable")
    failing_dispatcher = LIFECYCLE.PlannerMethodLifecycle(
        object(),
        [LIFECYCLE.PlannerMethod("inner_monologue", {"initialize": Mock(side_effect=failure)})],
    )
    with pytest.raises(RuntimeError, match="inner_monologue.*initialize") as error:
        failing_dispatcher.emit("initialize")
    assert error.value.__cause__ is failure


def test_lifecycle_generator_precedence():
    planner = types.SimpleNamespace(generate_action_response=Mock(return_value="default"))
    assert LIFECYCLE.PlannerMethodLifecycle(planner, []).generate("task") == "default"

    phase, cycle = Mock(return_value="phase"), Mock(return_value="cycle")
    dispatcher = LIFECYCLE.PlannerMethodLifecycle(
        planner,
        [
            LIFECYCLE.PlannerMethod("cycle", generate=cycle, generation_priority=2),
            LIFECYCLE.PlannerMethod("phase", generate=phase, generation_priority=1),
        ],
    )
    assert dispatcher.generate("task") == "cycle"
    cycle.assert_called_once_with(planner, "task")
    phase.assert_not_called()


def test_reporting_separates_planners_includes_smart_llm_and_propagates_errors():
    def copal_planner(recoveries, failed_skills):
        return types.SimpleNamespace(
            use_copal=True,
            replanning_count=8,
            copal_recovery_metrics=types.SimpleNamespace(
                get_metrics=lambda: {
                    "copal_rstc": 3,
                    "copal_successful_recoveries": recoveries,
                    "copal_total_attempts": 1,
                }
            ),
            copal_context_builder=types.SimpleNamespace(
                get_statistics=lambda: {"failure_count": failed_skills},
                history_manager=types.SimpleNamespace(_history=[]),
            ),
        )

    result = REPORTING.collect_method_metrics({0: copal_planner(1, 4), 3: copal_planner(0, 2)}, [])
    assert result["0"]["copal"]["copal_failure_count"] == 4
    assert result["0"]["copal"]["copal_mtbf"] == 2
    assert result["3"]["copal"]["copal_mtbf"] == 4
    assert result["3"]["copal"]["copal_mttr_valid"] is False

    smart_res = REPORTING.collect_method_metrics(types.SimpleNamespace(smart_llm_plan={"tasks": ["t1"]}), [])
    assert smart_res["centralized"]["smart_llm"] == {"method": "smart_llm", "plan": {"tasks": ["t1"]}}

    broken = copal_planner(1, 1)
    broken.copal_recovery_metrics.get_metrics = Mock(side_effect=ValueError("broken metrics"))
    with pytest.raises(ValueError, match="broken metrics"):
        REPORTING.collect_method_metrics(broken, [])


# ---------------------------------------------------------------------------
# CLARE
# ---------------------------------------------------------------------------


class _FeatureEncoder:
    vectors = {
        "put cup": [1.0, 0.0, 0.0],
        "place cup": [0.9999, 0.01, 0.0],
        "open drawer": [0.0, 1.0, 0.0],
    }

    def encode(self, texts, **kwargs):
        return np.asarray([self.vectors[text] for text in texts], dtype=float)


def test_clare_subspace_expansion_reuse_and_frozen_roundtrip(tmp_path):
    assert IMPLEMENTATION == "clare"
    manager = AdapterManager(tmp_path)
    router = TaskRouter(manager, encoder=_FeatureEncoder(), embedding_model="test-features")
    trainer = CLAREEvolutionTrainer(manager, router)

    for instruction in ("put cup", "place cup", "open drawer"):
        for _ in range(3):
            trainer.record_episode(
                instruction,
                None,
                {"task_state_success": True, "task_percent_complete": 1.0},
                [{"action": "Navigate", "response": "completed"}],
            )
        if instruction == "put cup":
            first = trainer.evolve_batch(["ep-1"])[0]
            old_model = manager.discriminators[first["task_id"]].to_dict()
            old_context = manager.get_context_for_prompt(first["adapter_id"])
        elif instruction == "place cup":
            reused = trainer.evolve_batch(["ep-2"])[0]
        else:
            expanded = trainer.evolve_batch(["ep-3"])[0]

    assert first["is_new_adapter"] is True
    assert reused["is_new_adapter"] is False
    assert reused["adapter_id"] == first["adapter_id"]
    assert expanded["is_new_adapter"] is True
    assert len(manager.adapters) == 2
    assert len(manager.discriminators) == 3
    assert manager.discriminators[first["task_id"]].to_dict() == old_model
    assert manager.get_context_for_prompt(first["adapter_id"]) == old_context

    loaded = AdapterManager(tmp_path)
    loaded_router = TaskRouter(loaded, encoder=_FeatureEncoder(), embedding_model="test-features")
    assert loaded_router.route("put cup").matched_task_id == first["adapter_id"]
    payload = json.loads(loaded.registry_path.read_text(encoding="utf-8"))
    assert payload["implementation"] == "clare"
    assert payload["schema_version"] == 2

    model = ReconstructionModel.fit(
        np.array([[-2, 0.01, 0], [-1, -0.01, 0], [1, -0.01, 0], [2, 0.01, 0]]),
        task_id="a",
        adapter_id="a",
        embedding_model="test-features",
        latent_dim=1,
        min_samples=3,
        error_std_floor=1e-4,
    )
    assert model.basis.shape == (1, 3)
    assert model.novelty([[0, 2, 0]]) > 100


def test_clare_continual_auc_fwt_nbt():
    tracker = ContinualMetricsTracker()
    for task in ("a", "b", "c"):
        tracker.record_learning_task(task)
    for stage, task, rate in ((0, "a", 0.8), (1, "a", 0.6), (2, "a", 0.4), (1, "b", 0.9), (2, "b", 0.7), (2, "c", 1.0)):
        tracker.record_stage_evaluation(stage, task, rate)
    assert tracker.compute_auc() == pytest.approx(80.0)
    assert tracker.compute_fwt() == pytest.approx(90.0)
    assert tracker.compute_nbt() == pytest.approx(25.0)
    assert tracker.compute_bwt() == pytest.approx(-30.0)


# ---------------------------------------------------------------------------
# CycleVLA
# ---------------------------------------------------------------------------


@pytest.fixture
def cyclevla_components(monkeypatch):
    package = types.ModuleType("cycle_test_components")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "cycle_test_components", package)
    modules = {}
    for name in ("mbr_sampler", "vlm_predictor", "rollback"):
        modules[name] = _load_temp(f"cycle_test_components.{name}", f"planner/cyclevla/{name}.py", monkeypatch)
    modules["subtasks"] = _load_temp("cycle_test_subtasks", "planner/cyclevla/subtask_manager.py", monkeypatch)
    eval_stub = types.ModuleType("habitat_llm.evaluation.analysis.methods.cyclevla")
    eval_stub.SubtaskManager = modules["subtasks"].SubtaskManager
    monkeypatch.setitem(sys.modules, "habitat_llm.evaluation.analysis.methods.cyclevla", eval_stub)
    modules["pipeline"] = _load_temp("cycle_test_components.cycle_planner", "planner/cyclevla/cycle_planner.py", monkeypatch)
    return types.SimpleNamespace(**modules)


def test_cyclevla_structured_distance_and_density_pocket_mbr(cyclevla_components, monkeypatch):
    mbr = cyclevla_components.mbr_sampler
    reference = mbr.canonical_actions({0: ("Pick", "apple_1", None), 1: ("Wait", None, None)})
    normalized = mbr.canonical_actions({1: ("wait", "", None), 0: (" PICK ", " APPLE_1 ", None)})
    wrong_target = mbr.canonical_actions({0: ("Pick", "apple_2", None), 1: ("Wait", None, None)})
    assert mbr.action_distance(reference, normalized) == 0
    assert mbr.action_distance(reference, wrong_target) == pytest.approx(0.25)

    monkeypatch.setattr(mbr, "action_distance", lambda a, b: abs(a - b))
    candidates = [0, 0.01, 0.02, 4, 5, 6, 7, 8]
    selected, info = mbr.select_mbr_candidate(candidates)
    assert selected == 1
    assert set(info["pocket"]) == {0, 1, 2}
    assert mbr.select_mbr_candidate(candidates, "global_medoid")[0] == 3


def test_cyclevla_verifier_rollback_and_pipeline_metadata(cyclevla_components):
    client = Mock()
    client.generate.return_value = '{"decision":"complete", "target_subtask":null, "postconditions_satisfied":false, "evidence":"missing"}'
    verifier = cyclevla_components.vlm_predictor.CycleVLMPredictor(client, {"verification_attempts": 2})
    manager = cyclevla_components.subtasks.SubtaskManager(Mock(), {"max_retries_per_subtask": 1})
    manager.subtasks = [
        cyclevla_components.subtasks.Subtask(0, "pick apple", postconditions=["holding apple"], expected_tools=["Pick"], status="active", start_step=0),
        cyclevla_components.subtasks.Subtask(1, "place apple", postconditions=["apple on table"], expected_tools=["Place"]),
    ]
    with pytest.raises(RuntimeError, match="exhausted 2"):
        verifier.predict_and_plan({}, manager.subtasks[0], manager.subtasks, 1.0)
    with pytest.raises(ValueError, match="observation_mode=semantic_state"):
        cyclevla_components.vlm_predictor.CycleVLMPredictor(client, {"use_images": True})

    world = {"graph_snapshot_hash": "current", "object_positions": {"apple": {"parent": "floor"}}}
    builder = types.SimpleNamespace(base_prompt="base", prompt_history=[{"role": "user", "content": "initial"}])
    planner_rb = types.SimpleNamespace(
        curr_prompt="old prompt",
        trace="executed trace",
        replanning_count=2,
        prompt_builder=builder,
        use_prompt_builder=True,
        _refresh_prompt=Mock(),
        perception_connector=types.SimpleNamespace(extract_world_state=Mock(return_value=world)),
        env_interface=object(),
        add_method_feedback=Mock(),
        cyclevla_events=[],
    )
    rollback = cyclevla_components.rollback.CognitiveRollbackTool(planner_rb)
    rollback.save_checkpoint(0, {"graph_snapshot_hash": "checkpoint"})
    builder.prompt_history.append({"role": "assistant", "content": "later"})
    assert rollback.rollback_to(0, from_subtask_idx=0)
    assert builder.prompt_history == [{"role": "user", "content": "initial"}]
    assert world["object_positions"]["apple"]["parent"] == "floor"

    llm = Mock(keep_message_history=False)
    llm.generate.return_value = '[{"instruction":"pick apple", "preconditions":[], "postconditions":["holding apple"], "expected_tools":["Pick"]}]'
    planner_pipe = types.SimpleNamespace(
        planner_config={"cyclevla": {}},
        llm=llm,
        tool_list=["Pick"],
        perception_connector=types.SimpleNamespace(extract_world_state=Mock(return_value=world)),
        curr_prompt="task",
        trace="task",
        replanning_count=0,
        prompt_builder=None,
        enqueue_context_update=Mock(),
        generate_action_response=Mock(return_value="pick action"),
    )
    assert cyclevla_components.pipeline.run_cycle_pipeline(planner_pipe, "pick apple", object(), {}) == "pick action"
    metadata = cyclevla_components.pipeline.get_cycle_statistics(planner_pipe)
    assert metadata["method"] == "cyclevla"
    assert metadata["cyclevla_observation_mode"] == "semantic_state"


# ---------------------------------------------------------------------------
# SayCan and Inner Monologue
# ---------------------------------------------------------------------------


def test_saycan_echo_scoring_log_space_ranking_and_reporting():
    prefix = "task\n"
    response = Mock()
    response.json.return_value = {
        "choices": [
            {"index": 1, "text": prefix + "B[]", "logprobs": {"text_offset": [0, 5, 6], "token_logprobs": [None, -2.0, -0.5]}},
            {"index": 0, "text": prefix + "A[]", "logprobs": {"text_offset": [0, 5, 6], "token_logprobs": [None, -1.0, -0.25]}},
        ]
    }
    llm = types.SimpleNamespace(
        inference_mode="vllm",
        session=types.SimpleNamespace(post=Mock(return_value=response)),
        vllm_url="http://localhost/v1/completions",
        generation_params=types.SimpleNamespace(engine="test"),
    )
    scores, source = SAYCAN_LANG.score_continuations(llm, prefix, ["A[]", "B[]"])
    assert scores == [-1.25, -2.5]
    assert source == "vllm_echo_conditional_token_logprobs"

    model = types.SimpleNamespace(get_affordance_with_details=lambda *args: (0.5, {}))
    scored = SAYCAN_SCORE.CandidateScorer(model).score_candidates(
        [
            {"action": "Pick[a]", "language_logprob": -1100, "language_score_source": "test"},
            {"action": "Pick[b]", "language_logprob": -1000, "language_score_source": "test"},
        ],
        0,
        None,
    )
    assert scored[0].action == "Pick[b]"

    aff = SAYCAN_AFF.AffordanceModel(types.SimpleNamespace())
    aff._holding = Mock(return_value=(True, 7))
    aff._object_id = Mock(return_value=7)
    aff._proximity = Mock(return_value=(True, {"distance": 1.0}))
    score, details = aff.get_affordance_with_details("Place", "mug, on, table", 1)
    assert score == 1.0
    assert details["score_source"] == "saycan"

    stability_cls = _source_class("planner/saycan/stability_monitor.py", "StabilityMonitor", ScoredCandidate=SAYCAN_SCORE.ScoredCandidate)
    assert stability_cls is not None
    analysis = {
        "summary": {
            "mean_say_score": 0.2,
            "mean_can_score": 0.5,
            "mean_total_score": 0.1,
            "stability_violations": 1,
            "stability_violation_rate": 0.5,
            "std_total_score": 0.25,
        },
        "affordance_analysis": {"by_skill": {"Pick": 0.5}},
    }
    planner_rep = types.SimpleNamespace(
        saycan_enabled=True,
        saycan_analyzer=types.SimpleNamespace(
            analyze_episode=lambda: analysis,
            step_data=[types.SimpleNamespace(candidates=[types.SimpleNamespace(language_score_source="test_token_logprobs")])],
        ),
        saycan_policy=types.SimpleNamespace(
            stability_monitor=types.SimpleNamespace(compute_score_variance=Mock(return_value=0.04), score_history=[0.0, 0.2])
        ),
    )
    metrics = REPORTING.collect_saycan_metrics(planner_rep, [])
    assert metrics["method"] == "saycan"
    assert metrics["affordance_score_source"] == "saycan"
    assert metrics["score_variance"] == pytest.approx(0.0625)


def test_inner_monologue_feedback_timing_detection_and_reporting(monkeypatch):
    inject = Mock()
    monkeypatch.setattr(INNER_INT, "generate_and_inject_feedback", inject)
    planner = types.SimpleNamespace(
        replanning_count=1,
        last_high_level_actions={0: ("Pick", "mug", None)},
        perception_connector=types.SimpleNamespace(extract_world_state=Mock(return_value={"observed": True})),
        env_interface=object(),
    )
    INNER_INT.process_inner_monologue_execution(planner, {0: ""}, True)
    inject.assert_not_called()
    INNER_INT.process_inner_monologue_execution(planner, {0: "Successful execution!"}, False)
    INNER_INT.process_inner_monologue_execution(planner, {0: "Successful execution!"}, False)
    inject.assert_called_once_with(planner, {0: "Successful execution!"}, {"observed": True})

    detector = INNER_SUCC.SuccessDetector({"check_state_changes": True})
    assert INNER_SUCC.SuccessDetector().detect_success(0, ("Pick", "mug", None), "", {})["success"] is None
    assert INNER_SUCC.SuccessDetector().detect_success(0, ("Pick", "mug", None), "Error: collision", {})["success"] is False
    world = {"agent_holdings": {"0": {"held_object": None}, "1": {"held_object": "mug"}}}
    assert detector.detect_success(0, ("Pick", "mug", None), "Success", world)["success"] is False
    assert detector.detect_success(1, ("Pick", "mug", None), "Success", world)["success"] is True

    stats = {
        "feedback_count": 10,
        "success_count": 3,
        "failure_count": 1,
        "thought_generation_count": 2,
        "correction_attempts": 1,
        "correction_successes": 1,
        "feedback_source_counts": {"scene_description": 10},
    }
    planner_rep = types.SimpleNamespace(
        inner_monologue_enabled=True,
        replanning_count=5,
        feedback_generator=types.SimpleNamespace(get_statistics=lambda: stats),
    )
    metrics = REPORTING.collect_inner_monologue_metrics(planner_rep, [])
    assert metrics["method"] == "inner_monologue"
    assert metrics["feedback_success_rate"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# CoPAL and SMART-LLM
# ---------------------------------------------------------------------------


def test_copal_feedback_recovery_and_finalize():
    copal = importlib.import_module("habitat_llm.planner.copal.planner_integration")
    planner = types.SimpleNamespace(
        copal_config={},
        replanning_count=1,
        last_high_level_actions={0: ("Pick", "cup", ""), 1: ("Navigate", "table", "")},
        add_method_feedback=Mock(),
    )
    copal.initialize_copal(planner)
    copal.process_copal_feedback(planner, {0: "Failed: hands full", 1: "Successful execution"})
    assert planner.copal_recovery_metrics.is_in_recovery() is True
    assert planner._copal_failed_agents == {0}
    text = planner.add_method_feedback.call_args.args[1]
    assert all(label in text for label in ("Error:", "Reason:", "Suggestion:"))

    planner.replanning_count += 1
    copal.process_copal_feedback(planner, {0: "Successful execution"})
    assert planner.copal_recovery_metrics.is_in_recovery() is False

    copal.process_copal_feedback(planner, {0: "Failed: collision"})
    copal.finalize_copal(planner, "task", {}, {})
    metrics = planner.copal_recovery_metrics.get_metrics()
    assert metrics["copal_total_attempts"] == 2
    assert metrics["copal_failed_recoveries"] == 1


def test_smart_llm_stages_validation_and_dag_checks():
    tasks = [
        {"id": "get", "description": "take cup", "required_skills": ["Pick"], "depends_on": []},
        {"id": "put", "description": "place cup", "required_skills": ["Place"], "depends_on": ["get"]},
    ]
    capabilities = {2: ["Pick"], 5: ["Place"]}
    coalitions = {"get": [2], "put": [5]}
    allocation = [{"task_id": "get", "agent_ids": [2]}, {"task_id": "put", "agent_ids": [5]}]

    responses = [json.dumps({"tasks": tasks}), json.dumps({"coalitions": coalitions}), json.dumps({"allocation": allocation})]
    planner = types.SimpleNamespace(
        agents=[types.SimpleNamespace(uid=uid, tools=dict.fromkeys(skills)) for uid, skills in capabilities.items()],
        llm=types.SimpleNamespace(generate=Mock(side_effect=responses)),
        method_lifecycle=types.SimpleNamespace(emit=Mock()),
        curr_prompt="Cup is on the counter.",
        enqueue_context_update=Mock(),
        generate_action_response=Mock(return_value="Agent_2_Action: Pick[cup]"),
    )
    SMART_LLM.reset_smart_llm(planner)
    assert "Pick[cup]" in SMART_LLM.generate_smart_llm(planner, "move cup")
    assert planner.llm.generate.call_count == 3
    SMART_LLM.generate_smart_llm(planner, "move cup")
    assert planner.llm.generate.call_count == 3

    with pytest.raises(ValueError, match="lacks skills"):
        SMART_LLM.validate_coalitions(tasks, {"get": [5], "put": [5]}, capabilities)
    with pytest.raises(ValueError, match="dependencies"):
        SMART_LLM.validate_allocation(tasks, coalitions, list(reversed(allocation)), capabilities)
    with pytest.raises(ValueError, match="DAG"):
        SMART_LLM.validate_tasks([{**tasks[0], "depends_on": ["put"]}, tasks[1]], capabilities)
