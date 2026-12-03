"""Experiment configuration, seed lifecycle and output path preparation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from habitat_llm.evaluation.perturbation import PerturbationSpec, spec_artifact_key
from omegaconf import DictConfig, OmegaConf


def deep_merge_dicts(
    base: Dict[str, Any], updates: Mapping[str, Any]
) -> Dict[str, Any]:
    """Recursively merge *updates* into *base* without dropping defaults."""
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge_dicts(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def extract_resilience_cfg(
    config: DictConfig,
    defaults: Dict[str, Any],
) -> Dict[str, Any]:
    """Read ``resilience.*`` from the merged Hydra config with fallbacks."""
    merged = dict(defaults)
    raw = (
        OmegaConf.select(config, "resilience")
        if hasattr(config, "resilience")
        else None
    )
    if raw is not None:
        resolved = OmegaConf.to_container(raw, resolve=True)
        if isinstance(resolved, Mapping):
            merged = deep_merge_dicts(
                merged, {str(k): v for k, v in resolved.items()}
            )
    if not isinstance(merged.get("perturbations"), (list, tuple)):
        merged["perturbations"] = [str(merged["perturbations"])]
    if not isinstance(merged.get("seeds"), (list, tuple)):
        merged["seeds"] = [int(merged["seeds"])]
    if not isinstance(merged.get("intensities"), (list, tuple)):
        merged["intensities"] = [float(merged["intensities"])]
    return merged


def _stage_baseline_support_config(
    stage_baseline_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return statistical support settings; ``formal`` is a legacy alias."""

    configured = stage_baseline_cfg.get("support")
    if configured is None:
        configured = stage_baseline_cfg.get("formal", {})
    return dict(configured or {})


def resolve_stage_baseline_seed_lifecycle(
    resilience_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Resolve the calibration/evaluation seed lifecycle and pairing policy."""

    stage_cfg = resilience_cfg.get("stage_baseline", {}) or {}
    lifecycle = stage_cfg.get("seed_lifecycle", {}) or {}
    enabled = bool(lifecycle.get("enabled", False))
    calibration = [
        int(value)
        for value in lifecycle.get(
            "initial_calibration_seeds",
            lifecycle.get("calibration_seeds", [0, 1, 2]),
        )
    ]
    evaluation = [
        int(value)
        for value in lifecycle.get("evaluation_seeds", [0, 1, 2])
    ]
    if enabled:
        if not calibration or not evaluation:
            raise ValueError(
                "StageBaseline seed lifecycle requires non-empty calibration "
                "and evaluation seed sets"
            )
    else:
        legacy = [int(value) for value in resilience_cfg.get("seeds", [0])]
        calibration = list(legacy)
        evaluation = list(legacy)
    return {
        "enabled": enabled,
        "calibration_seeds": list(dict.fromkeys(calibration)),
        "evaluation_seeds": list(dict.fromkeys(evaluation)),
        "disjoint": not bool(set(calibration) & set(evaluation)) if enabled else False,
        "allow_paired_seeds": True,
    }


def spec_output_dir(
    resilience_output_dir: Path,
    spec: PerturbationSpec,
) -> Path:
    return resilience_output_dir / spec_artifact_key(spec)


def partition_specs(
    specs: Sequence[PerturbationSpec],
    clean_tag: str,
) -> Tuple[List[PerturbationSpec], List[PerturbationSpec]]:
    clean_specs: List[PerturbationSpec] = []
    other_specs: List[PerturbationSpec] = []
    for spec in specs:
        if spec.is_clean or str(spec.kind) == str(clean_tag):
            clean_specs.append(spec)
        else:
            other_specs.append(spec)
    return clean_specs, other_specs


def resolve_baseline_output_path(
    base_results_dir: Path,
    resilience_cfg: Mapping[str, Any],
) -> Path:
    return (
        base_results_dir
        / str(resilience_cfg.get("output_subdir", "resilience"))
        / str(resilience_cfg.get("baseline_json", "stage_baseline.json"))
    )


def habitat_llm_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_persistent_baseline_dir(
    stage_baseline_cfg: Mapping[str, Any],
) -> Path:
    raw_dir = str(
        stage_baseline_cfg.get(
            "persistent_store_dir",
            "evaluation/stage_baselines",
        )
    )
    path = Path(raw_dir)
    if path.is_absolute():
        return path
    return habitat_llm_root() / path


def inject_baseline_path(cfg: DictConfig, baseline_path: Path) -> None:
    if cfg.get("evaluation") is None:
        cfg.evaluation = OmegaConf.create({})
    if cfg.evaluation.get("rebound_tracker") is None:
        cfg.evaluation.rebound_tracker = OmegaConf.create({})
    cfg.evaluation.rebound_tracker.baseline_path = str(
        Path(baseline_path).expanduser().resolve()
    )



def register_hydra_configuration() -> None:
    """Register server-side schemas and resolvers before CLI composition."""
    import importlib
    from habitat.config.default_structured_configs import HabitatConfigPlugin, register_hydra_plugin
    from habitat_baselines.config.default_structured_configs import HabitatBaselinesConfigPlugin

    register_hydra_plugin(HabitatConfigPlugin)
    register_hydra_plugin(HabitatBaselinesConfigPlugin)
    importlib.import_module("habitat_llm.agent.env.actions")
    if not OmegaConf.has_resolver("file_stem"):
        OmegaConf.register_new_resolver("file_stem", lambda value: Path(value).stem)
