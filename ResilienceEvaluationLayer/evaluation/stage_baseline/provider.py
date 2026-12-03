"""Resolve and validate statistical reference artifacts independently of runners."""
from __future__ import annotations
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional
from omegaconf import OmegaConf
from . import StageBaselineEstimator, judge_models_match

logger = logging.getLogger(__name__)


class StageBaselineProvider:
    def __init__(self, evaluation_config: Any, root_config: Any = None):
        self.evaluation_runner_config = evaluation_config
        self.root_config = root_config
        self._stage_baselines = None
        self._stage_baselines_path = None
        self._cache_identity = None
        self.metadata = {}
        self.reason = ""

    def _hydra_root_config(self) -> Any:
        """Full Hydra config (workspace root).
        """
        return self.root_config

    def _resolve_persistent_baseline_fallback(self) -> Optional[str]:
        """Resolve the Judge-scoped baseline outside timestamped run outputs."""
        cfg = self.evaluation_runner_config
        root = self._hydra_root_config()

        def _select(conf: Any, key: str) -> Any:
            if conf is None:
                return None
            return OmegaConf.select(conf, key, default=None)

        raw_dir = (
            _select(cfg, "resilience.stage_baseline.persistent_store_dir")
            or _select(root, "resilience.stage_baseline.persistent_store_dir")
            or "evaluation/stage_baselines"
        )
        latest_alias = (
            _select(cfg, "resilience.stage_baseline.latest_alias")
            or _select(root, "resilience.stage_baseline.latest_alias")
            or "stage_baseline_latest.json"
        )
        if not latest_alias:
            return None
        judge_model = (
            _select(root, "resilience.stage_baseline.judge_model")
            or _select(root, "evaluation.critic.llm_model")
            or _select(root, "evaluation.adca.llm_model")
            or _select(cfg, "critic.llm_model")
            or "unconfigured-judge"
        )
        judge_slug = re.sub(
            r"[^A-Za-z0-9._-]+", "-", str(judge_model)
        ).strip("-._") or "unconfigured-judge"
        statistics_subdir = (
            _select(root, "resilience.stage_baseline.statistics_subdir")
            or _select(cfg, "resilience.stage_baseline.statistics_subdir")
            or "statistics"
        )
        persistent_dir = Path(str(raw_dir))
        if not persistent_dir.is_absolute():
            persistent_dir = Path(__file__).resolve().parents[2] / persistent_dir
        judge_root = persistent_dir / judge_slug

        # Cumulative StageBaseline fitting stores a stable pointer under the
        # Judge-scoped evidence contract.  The pointer contains a path relative
        # to its contract directory; the snapshot itself is independent of the
        # current Hydra outputs/<timestamp> directory.
        contracts_root = judge_root / "contracts"
        preferred_pointer = contracts_root / "judge_episode_baseline" / "latest.json"
        pointer_paths = [preferred_pointer]
        if contracts_root.is_dir():
            pointer_paths.extend(
                sorted(
                    (
                        path
                        for path in contracts_root.glob("*/latest.json")
                        if path != preferred_pointer
                    ),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            )
        for pointer_path in pointer_paths:
            if not pointer_path.is_file():
                continue
            try:
                with open(pointer_path, "r", encoding="utf-8") as handle:
                    pointer = json.load(handle)
                contract_root = pointer_path.parent
                snapshot_path = contract_root / str(
                    pointer.get("snapshot_path") or ""
                )
                if snapshot_path.is_file():
                    return str(snapshot_path.resolve())
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
                continue

        legacy_alias = (
            judge_root / str(statistics_subdir) / str(latest_alias)
        )
        return str(legacy_alias.resolve()) if legacy_alias.is_file() else None

    def _critic_phase(self) -> str:
        root = self._hydra_root_config()
        phase = ""
        if root is not None:
            phase = str(
                OmegaConf.select(
                    root,
                    "evaluation.critic.phase",
                    default="",
                )
                or ""
            )
        if not phase:
            phase = str(
                OmegaConf.select(
                    self.evaluation_runner_config,
                    "critic.phase",
                    default="evaluation",
                )
                or "evaluation"
            )
        return phase.strip().lower()

    @staticmethod
    def _configured_path(path: Any) -> Path:
        candidate = Path(os.path.expanduser(str(path)))
        if candidate.is_absolute():
            return candidate
        return Path(__file__).resolve().parents[2] / candidate

    def _resolve_baseline_path(self) -> Optional[str]:
        """Resolve the ``stage_baseline.json`` path from Hydra config.

        Lookup order:

        1. An existing explicit ``evaluation.rebound_tracker.baseline_path``.
        2. The Judge-scoped persistent snapshot selected by ``latest.json``.
        3. An existing run-local baseline under ``paths.results_dir``.

        Missing explicit paths are ignored because they commonly point into a
        previous Hydra ``outputs/<timestamp>`` directory.
        """
        cfg = self.evaluation_runner_config
        root = self._hydra_root_config()

        def _select(conf: Any, key: str) -> Any:
            if conf is None:
                return None
            return OmegaConf.select(conf, key, default=None)

        strict = _select(root, "resilience.stage_baseline.alignment_scope") == "frozen_critic"
        if strict:
            path = _select(cfg, "rebound_tracker.baseline_path") or _select(root, "resilience.stage_baseline.snapshot_path")
            if not path:
                raise ValueError("Frozen StageBaseline requires an explicit snapshot path")
            candidate = self._configured_path(path)
            if not candidate.is_file():
                raise ValueError(f"Frozen StageBaseline snapshot is missing: {candidate}")
            return str(candidate.resolve())

        # 1: explicit path on the evaluation subtree (usual case). A stale
        # path from an older outputs/<timestamp> run does not shadow the
        # persistent Judge-scoped snapshot.
        path = _select(cfg, "rebound_tracker.baseline_path")
        if path:
            candidate = self._configured_path(path)
            if candidate.is_file():
                return str(candidate.resolve())
        # 2: full Hydra root nests rebound settings under ``evaluation.*``.
        path = _select(root, "evaluation.rebound_tracker.baseline_path")
        if path:
            candidate = self._configured_path(path)
            if candidate.is_file():
                return str(candidate.resolve())

        # 3: the persistent store is the cross-run source of truth. It is not
        # nested under Hydra's timestamped results directory.
        persistent_fallback = self._resolve_persistent_baseline_fallback()
        if persistent_fallback:
            return persistent_fallback

        # 4: a run-local baseline is useful only when it already exists.
        baseline_json = (
            _select(cfg, "resilience.baseline_json")
            or _select(root, "resilience.baseline_json")
            or "stage_baseline.json"
        )
        output_subdir = (
            _select(cfg, "resilience.output_subdir")
            or _select(root, "resilience.output_subdir")
            or "resilience"
        )
        results_dir = _select(cfg, "paths.results_dir") or _select(root, "paths.results_dir")
        if results_dir:
            run_local_path = os.path.join(
                str(results_dir),
                str(output_subdir),
                str(baseline_json),
            )
            if os.path.isfile(run_local_path):
                return str(Path(run_local_path).resolve())
        return None

    def load(self) -> Dict[tuple, Any]:
        """Load and cache the per-anchor stage baselines mapping."""
        phase = self._critic_phase()
        if phase in {"train", "training_collect", "reference"}:
            self._stage_baselines = {}
            self._stage_baselines_path = None
            self.metadata = {"critic_phase": phase}
            self.reason = (
                "stage_baseline_calibration_in_progress"
                if phase == "reference"
                else "stage_baseline_not_used_for_critic_training"
            )
            return {}
        path = self._resolve_baseline_path()
        if not path:
            self._stage_baselines = {}
            self._stage_baselines_path = None
            self.metadata = {}
            self.reason = "stage_baseline_missing"
            return {}
        identity = tuple(OmegaConf.select(self.evaluation_runner_config, "critic." + key)
                         for key in ("llm_model", "state_encoder_id", "value_checkpoint_id"))
        if (self._stage_baselines is not None and self._stage_baselines_path == path
                and self._cache_identity == identity):
            return self._stage_baselines
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            metadata = dict(payload.get("metadata") or {})
            signature = dict(metadata.get("signature") or {})
            artifact_judge = str(
                metadata.get("judge_model") or signature.get("judge_model") or ""
            )
            root = self._hydra_root_config()
            configured_judge = str(
                (
                    OmegaConf.select(
                        root,
                        "evaluation.critic.llm_model",
                        default="",
                    )
                    if root is not None
                    else ""
                )
                or ""
            )
            if not configured_judge:
                configured_judge = str(
                    OmegaConf.select(
                        self.evaluation_runner_config,
                        "critic.llm_model",
                        default="",
                    )
                    or ""
                )
            if not judge_models_match(artifact_judge, configured_judge):
                self.metadata = metadata
                self.reason = "stage_baseline_judge_mismatch"
                logger.warning(
                    "Refusing StageBaseline %s: artifact Judge %r does not match "
                    "configured critic Judge %r.",
                    path,
                    artifact_judge,
                    configured_judge,
                )
                baselines = {}
            else:
                strict = root is not None and OmegaConf.select(root, "resilience.stage_baseline.alignment_scope") == "frozen_critic"
                if strict:
                    valid, reason, _ = StageBaselineEstimator.artifact_status(path, require_formal=True)
                    if not valid:
                        raise ValueError(reason)
                    for field in ("state_encoder_id", "value_checkpoint_id"):
                        expected = OmegaConf.select(root, "evaluation.critic." + field)
                        if not expected or metadata.get(field) != expected:
                            raise ValueError("stage_baseline_" + field + "_mismatch")
                baselines = StageBaselineEstimator.load(path)
                self.metadata = metadata
                self.reason = ""
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to load stage baselines from %s: %s", path, exc)
            baselines = {}
            self.metadata = {}
            self.reason = "stage_baseline_load_failed"
        self._stage_baselines = baselines
        self._stage_baselines_path = path
        self._cache_identity = identity
        if baselines:
            logger.info("Loaded %d stage baselines from %s", len(baselines), path)
        return baselines
