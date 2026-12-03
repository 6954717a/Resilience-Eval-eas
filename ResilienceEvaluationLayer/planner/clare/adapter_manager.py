"""Persistent skill adapters and reconstruction models for CLARE."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
import tempfile

from .reconstruction import FEATURE_SCHEMA, ReconstructionModel

IMPLEMENTATION = "clare"
REGISTRY_VERSION = 2


@dataclass(frozen=True)
class ContextAdapter:
    """A frozen prompt skill summarized from observed PARTNR task outcomes."""
    task_id: str
    description: str
    context_template: str
    success_patterns: tuple[str, ...] = ()
    failure_patterns: tuple[str, ...] = ()
    performance: dict[str, int] = field(
        default_factory=lambda: {"episodes": 0, "successes": 0}
    )


class AdapterManager:
    """Commit a discriminator and its adapter link as one atomic snapshot."""
    def __init__(self, output_dir: Path, max_adapters: int = 20) -> None:
        if max_adapters < 1:
            raise ValueError("CLARE max_adapters must be positive")
        self.output_dir = Path(output_dir)
        self.max_adapters = max_adapters
        self.adapters: dict[str, ContextAdapter] = {}
        self.discriminators: dict[str, ReconstructionModel] = {}
        self.registry_path = self.output_dir / "clare_adapters.json"
        if self.registry_path.is_file():
            self._load()

    def get_adapter(self, task_id: str) -> ContextAdapter | None:
        return self.adapters.get(task_id)

    def get_context_for_prompt(self, task_id: str) -> str:
        return self.adapters[task_id].context_template

    def commit_task(self, model: ReconstructionModel, adapter: ContextAdapter | None = None) -> None:
        if model.task_id in self.discriminators:
            raise ValueError(f"CLARE discriminator is already frozen: {model.task_id}")
        next_adapters = dict(self.adapters)
        if adapter is not None:
            if adapter.task_id in next_adapters:
                raise ValueError(f"CLARE adapter is already frozen: {adapter.task_id}")
            if len(next_adapters) >= self.max_adapters:
                raise RuntimeError("CLARE adapter capacity reached; increase max_adapters to retain prior skills")
            next_adapters[adapter.task_id] = adapter
        if model.adapter_id not in next_adapters:
            raise ValueError(f"CLARE adapter link requires an existing skill: {model.adapter_id}")
        next_models = {**self.discriminators, model.task_id: model}
        self._persist(next_adapters, next_models)
        self.adapters = next_adapters
        self.discriminators = next_models

    def record_outcome(self, task_id: str, success: bool) -> None:
        adapter = self.adapters[task_id]
        performance = {
            "episodes": adapter.performance["episodes"] + 1,
            "successes": adapter.performance["successes"] + int(success),
        }
        next_adapters = {**self.adapters, task_id: replace(adapter, performance=performance)}
        self._persist(next_adapters, self.discriminators)
        self.adapters = next_adapters

    def _load(self) -> None:
        data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if data.get("schema_version") != REGISTRY_VERSION:
            raise ValueError(
                f"CLARE registry requires schema_version={REGISTRY_VERSION}: "
                f"{self.registry_path}; choose a fresh output_dir for reconstruction routing"
            )
        if data.get("implementation") != IMPLEMENTATION:
            raise ValueError("CLARE registry implementation mismatch")
        if data.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("CLARE registry feature_schema must match the configured observations")
        self.adapters = {
            key: ContextAdapter(**{
                **value,
                "success_patterns": tuple(value.get("success_patterns", ())),
                "failure_patterns": tuple(value.get("failure_patterns", ())),
            }) for key, value in data["adapters"].items()
        }
        self.discriminators = {
            key: ReconstructionModel.from_dict(value)
            for key, value in data["discriminators"].items()
        }
        for key, adapter in self.adapters.items():
            if key != adapter.task_id:
                raise ValueError("CLARE registry adapter identity must match its key")
        for key, model in self.discriminators.items():
            if key != model.task_id or model.adapter_id not in self.adapters:
                raise ValueError("CLARE registry discriminator links must reference stored adapters")
        if len(self.adapters) > self.max_adapters:
            raise ValueError("CLARE max_adapters must cover all stored adapters")

    def _persist(self, adapters, discriminators) -> None:
        payload = {
            "schema_version": REGISTRY_VERSION, "implementation": IMPLEMENTATION,
            "feature_schema": FEATURE_SCHEMA,
            "adapters": {key: asdict(value) for key, value in adapters.items()},
            "discriminators": {key: value.to_dict() for key, value in discriminators.items()},
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.output_dir,
                prefix=".clare-", suffix=".json", delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(payload, handle, indent=2, allow_nan=False)
            os.replace(temporary_path, self.registry_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
