"""Core perturbation injection, world-mutation atomicity, and CSV reporting tests."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types

import pytest


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _ensure_pkg(name: str, path: Path) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod
    return mod


def _load_module(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_perturbation_and_tables():
    _ensure_pkg("habitat_llm", _PACKAGE_ROOT)
    _ensure_pkg("habitat_llm.evaluation", _PACKAGE_ROOT / "evaluation")
    pert_pkg = _ensure_pkg("habitat_llm.evaluation.perturbation", _PACKAGE_ROOT / "evaluation" / "perturbation")
    _ensure_pkg("habitat_llm.evaluation.exports", _PACKAGE_ROOT / "evaluation" / "exports")

    pert_root = _PACKAGE_ROOT / "evaluation" / "perturbation"
    audit = _load_module("habitat_llm.evaluation.perturbation.audit", pert_root / "audit.py")
    bank = _load_module("habitat_llm.evaluation.perturbation.paraphrase_bank", pert_root / "paraphrase_bank.py")
    calibrator = _load_module("habitat_llm.evaluation.perturbation.calibrator", pert_root / "calibrator.py")
    injector = _load_module("habitat_llm.evaluation.perturbation.injector", pert_root / "injector.py")

    for attr, val in (
        ("PerturbationAudit", audit.PerturbationAudit),
        ("ParaphraseBank", bank.ParaphraseBank),
        ("CandidateAssessment", calibrator.CandidateAssessment),
        ("LLMCandidateCalibrator", calibrator.LLMCandidateCalibrator),
        ("PerturbationSpec", injector.PerturbationSpec),
        ("PerturbationInjector", injector.PerturbationInjector),
        ("derive_run_seed", injector.derive_run_seed),
        ("spec_artifact_key", injector.spec_artifact_key),
        ("build_perturbation_spec_grid", injector.build_perturbation_spec_grid),
    ):
        setattr(pert_pkg, attr, val)

    tables = _load_module(
        "habitat_llm.evaluation.exports.tables",
        _PACKAGE_ROOT / "evaluation" / "exports" / "tables.py",
    )
    return injector, tables


INJECTOR, TABLES = _load_perturbation_and_tables()
PerturbationInjector = INJECTOR.PerturbationInjector
PerturbationSpec = INJECTOR.PerturbationSpec


class _WorldGraph:
    def __init__(self) -> None:
        self.counterfactual_distractors: list[str] = []

    def get_world_descr(self) -> str:
        suffix = " ".join(self.counterfactual_distractors)
        return f"Furniture: table Objects: cup {suffix}".strip()


class _StateObject:
    def __init__(self, name: str = "cup_0", sim_handle: str = "cup.handle", states: dict | None = None) -> None:
        self.name = name
        self.sim_handle = sim_handle
        self.properties = {"states": dict(states or {"is_clean": False})}

    def set_state(self, update: dict) -> None:
        self.properties["states"].update(update)


class _StateWorldGraph:
    def __init__(self) -> None:
        self.obj = _StateObject()

    def get_all_objects(self):
        return [self.obj]


class _NoOpStateObject(_StateObject):
    def set_state(self, update: dict) -> None:
        del update


class _NoOpStateWorldGraph(_StateWorldGraph):
    def __init__(self) -> None:
        self.obj = _NoOpStateObject()


def _object_state_episode(predicate: str = "is_clean", handle: str = "cup.handle") -> dict:
    return {
        "episode_id": "78",
        "evaluation_propositions": [{"function_name": predicate, "args": {"object_handles": [handle]}}],
    }


# ---------------------------------------------------------------------------
# Perturbation spec, prompt rewriting, and paired identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("intensity", [-0.01, 1.01, math.nan, math.inf])
def test_spec_rejects_out_of_range_or_non_finite_intensity(intensity):
    with pytest.raises(ValueError):
        PerturbationSpec(kind="surface_rewrite", intensity=intensity)


def test_spec_rejects_non_numeric_intensity_and_unknown_kind():
    with pytest.raises(TypeError):
        PerturbationSpec(kind="surface_rewrite", intensity="0.5")
    with pytest.raises(TypeError):
        PerturbationSpec(kind="surface_rewrite", intensity=True)
    with pytest.raises(ValueError):
        PerturbationSpec(kind="unregistered_stress", intensity=0.5)


@pytest.mark.parametrize("kind", ["surface_rewrite", "filler_injection"])
def test_prompt_zero_intensity_is_exact_noop(kind):
    instruction = "Please pick up the cup and then put it on top of the table."
    injector = PerturbationInjector(PerturbationSpec(kind=kind, intensity=0.0))
    rewritten, audit = injector.rewrite_instruction_with_audit(instruction, {"episode_id": "78"})

    assert rewritten == instruction
    assert audit.requested == 0.0
    assert audit.realized == 0.0
    assert audit.valid and not audit.applied
    assert audit.reason == "zero_intensity"


@pytest.mark.parametrize("kind", ["surface_rewrite", "filler_injection"])
def test_prompt_operation_count_and_realized_dose_are_monotone(kind):
    instruction = "Please pick up the cup and then put it on top of the table."
    counts, realized = [], []
    for intensity in (0.0, 0.2, 0.5, 0.8, 1.0):
        injector = PerturbationInjector(PerturbationSpec(kind=kind, seed=4, intensity=intensity))
        _rewritten, audit = injector.rewrite_instruction_with_audit(instruction, {"episode_id": "78"})
        counts.append(audit.components.get("operation_count", 0))
        realized.append(audit.realized)

    assert counts == sorted(counts)
    assert realized == sorted(realized)
    assert counts[0] == 0 and realized[0] == 0.0
    assert counts[-1] >= 2 and realized[-1] == 1.0


def test_paired_run_seed_and_spec_artifact_identity_helpers():
    assert INJECTOR.derive_run_seed(123, 4) == INJECTOR.derive_run_seed(123, 4)
    assert INJECTOR.derive_run_seed(123, 4) != INJECTOR.derive_run_seed(123, 5)

    first = PerturbationSpec(kind="surface_rewrite", seed=4, intensity=0.101)
    second = PerturbationSpec(kind="surface_rewrite", seed=4, intensity=0.104)
    assert INJECTOR.spec_artifact_key(first) != INJECTOR.spec_artifact_key(second)


# ---------------------------------------------------------------------------
# World perturbation idempotence, atomicity, and deduplication
# ---------------------------------------------------------------------------


def test_begin_rollout_reapplies_to_rebuilt_world_graph():
    first_graph = _WorldGraph()
    env = types.SimpleNamespace(world_graph={0: first_graph})
    injector = PerturbationInjector(
        PerturbationSpec(kind="irrelevant_perturbation", seed=3, intensity=0.4),
        irrelevant_object_count=5,
    )

    first = injector.apply_world_perturbation_with_audit(env, {"episode_id": "78"})
    rebuilt_graph = _WorldGraph()
    env.world_graph = {0: rebuilt_graph}
    injector.begin_rollout()
    second = injector.apply_world_perturbation_with_audit(env, {"episode_id": "78"})

    assert first.valid and second.valid
    assert second is not first
    assert first_graph.counterfactual_distractors and rebuilt_graph.counterfactual_distractors


def test_multi_graph_partial_failure_rolls_back_and_is_idempotent():
    good_graph = _StateWorldGraph()
    bad_graph = _NoOpStateWorldGraph()
    env = types.SimpleNamespace(world_graph={0: good_graph, 1: bad_graph})
    injector = PerturbationInjector(PerturbationSpec(kind="object_state_toggle", intensity=1.0))

    first = injector.apply_world_perturbation_with_audit(env, _object_state_episode())
    second = injector.apply_world_perturbation_with_audit(env, _object_state_episode())

    assert not first.valid and not first.applied
    assert first.realized == 0.0
    assert good_graph.obj.properties["states"]["is_clean"] is False
    assert second is first
    assert first.components["per_agent"][0]["components"]["rollback_succeeded"] is True


def test_object_state_deduplicates_shared_furniture_across_agent_views():
    furniture = _StateObject(name="washer_0", sim_handle="washer.handle", states={"is_powered_on": False})

    class _FurnitureGraph:
        def get_all_objects(self):
            return []

        def get_all_furnitures(self):
            return [furniture]

    env = types.SimpleNamespace(world_graph={0: _FurnitureGraph(), 1: _FurnitureGraph()})
    injector = PerturbationInjector(PerturbationSpec(kind="object_state_toggle", intensity=1.0))
    audit = injector.apply_world_perturbation_with_audit(
        env, _object_state_episode("is_powered_on", "washer.handle")
    )

    assert audit.valid and audit.applied
    assert furniture.properties["states"]["is_powered_on"] is True
    assert audit.components["graph_count"] == 1
    assert audit.components["agent_view_count"] == 2


def test_world_adapter_without_observed_change_fails_closed():
    env = types.SimpleNamespace(world_graph={0: types.SimpleNamespace()})
    injector = PerturbationInjector(PerturbationSpec(kind="room_shift", intensity=1.0))
    audit = injector.apply_world_perturbation_with_audit(env, {"episode_id": "78"})

    assert not audit.valid and not audit.applied
    assert audit.realized == 0.0
    assert "unsupported_room_shift_adapter" in audit.reason


# ---------------------------------------------------------------------------
# Tabular CSV atomicity and schema validation
# ---------------------------------------------------------------------------


def test_exact_write_is_atomic_when_value_serialization_fails(tmp_path: Path):
    output_path = tmp_path / "evidence.csv"
    TABLES.write_csv_rows_exact(output_path, [{"metric": "old"}])
    original_bytes = output_path.read_bytes()

    class _ExplodingValue:
        def __str__(self) -> str:
            raise RuntimeError("cannot serialize")

    with pytest.raises(RuntimeError, match="cannot serialize"):
        TABLES.write_csv_rows_exact(output_path, [{"metric": _ExplodingValue()}])

    assert output_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob(f".{output_path.name}.*.tmp"))


def test_schema_aware_append_expands_without_dropping_existing_fields(tmp_path: Path):
    output_path = tmp_path / "evidence.csv"
    TABLES.write_csv_rows_exact(output_path, [{"episode_id": "1", "score": 0.5}])
    TABLES.append_csv_rows(output_path, [{"episode_id": "2", "diagnostic": "new"}], schema_policy="expand")

    assert output_path.read_text(encoding="utf-8").splitlines()[0] == "episode_id,score,diagnostic"
    assert TABLES.read_csv_rows(output_path) == [
        {"episode_id": "1", "score": "0.5", "diagnostic": ""},
        {"episode_id": "2", "score": "", "diagnostic": "new"},
    ]


def test_duplicate_columns_are_rejected(tmp_path: Path):
    output_path = tmp_path / "evidence.csv"
    with pytest.raises(TABLES.DuplicateColumnError, match="Duplicate CSV column"):
        TABLES.write_csv_rows_exact(output_path, [{"episode_id": "1"}], fieldnames=["episode_id", "episode_id"])

    output_path.write_text("episode_id,episode_id\n1,2\n", encoding="utf-8")
    with pytest.raises(TABLES.DuplicateColumnError, match="Duplicate CSV column"):
        TABLES.read_csv_rows(output_path)
