"""CLARE discriminator fitting and adapter updates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib

from habitat_llm.planner.clare.adapter_manager import AdapterManager, ContextAdapter, IMPLEMENTATION
from habitat_llm.planner.clare.expansion_controller import ExpansionController
from habitat_llm.planner.clare.router import TaskRouter


@dataclass(frozen=True)
class EvolutionResult:
    task_id: str
    adapter_id: str
    success: bool
    status: str
    n_episodes_used: int
    is_new_adapter: bool
    reconstruction_error: float | None = None
    reconstruction_rank: int | None = None
    implementation: str = IMPLEMENTATION

    def to_dict(self):
        return asdict(self)


def instruction_group_id(instruction: str) -> str:
    """Assign a storage identity; routing uses learned reconstruction features."""
    normalized = " ".join(instruction.split())
    return "task_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


class CLAREEvolutionTrainer:
    def __init__(
        self, adapter_manager: AdapterManager, router: TaskRouter,
        min_episodes_for_training: int = 3, max_patterns_per_adapter: int = 10,
    ) -> None:
        if min_episodes_for_training < router.min_samples or max_patterns_per_adapter < 1:
            raise ValueError("CLARE training requires router sample support and positive pattern capacity")
        self.adapter_manager = adapter_manager
        self.router = router
        self.min_episodes = min_episodes_for_training
        self.max_patterns = max_patterns_per_adapter
        self.expansion = ExpansionController()
        self._task_groups: dict[str, list[dict]] = {}

    def record_episode(self, instruction: str, task_id, info: dict, trajectory: list, observation_text: str = "") -> None:
        self._task_groups.setdefault(instruction_group_id(instruction), []).append({
            "instruction": instruction, "task_id": task_id,
            "info": dict(info), "trajectory": list(trajectory),
            "observation_text": observation_text,
        })

    @property
    def pending_episodes(self) -> list[dict]:
        return [episode for group in self._task_groups.values() for episode in group]

    def evolve_batch(self, episode_ids: list[str]) -> list[dict]:
        """Consume completed groups; partial groups remain available for later epochs."""
        if not episode_ids:
            raise ValueError("CLARE training batches require completed episode identities")
        results = []
        for task_id, episodes in list(self._task_groups.items()):
            if len(episodes) < self.min_episodes:
                continue
            features = self.router.embed(
                [episode["instruction"] for episode in episodes],
                [episode["observation_text"] for episode in episodes],
            )
            decision = self.expansion.decide(self.router, features)
            prior_stages = [
                key for key in self.adapter_manager.discriminators
                if key == task_id or key.startswith(task_id + "_stage_")
            ]
            if prior_stages and not decision.expand:
                results.append(EvolutionResult(
                    task_id, decision.adapter_id, False, "already_supported", len(episodes), False,
                ).to_dict())
                del self._task_groups[task_id]
                continue
            stage_id = task_id if not prior_stages else f"{task_id}_stage_{len(prior_stages) + 1}"
            adapter_id = stage_id if decision.expand else decision.adapter_id
            model = self.router.fit_discriminator(stage_id, adapter_id, features)
            adapter = self._build_adapter(stage_id, episodes) if decision.expand else None
            self.adapter_manager.commit_task(model, adapter)
            results.append(EvolutionResult(
                stage_id, adapter_id, True,
                "discriminator_fitted_adapter_created" if decision.expand else "discriminator_fitted_adapter_reused",
                len(episodes), decision.expand, model.error_mean, int(model.basis.shape[0]),
            ).to_dict())
            del self._task_groups[task_id]
        return results

    def _build_adapter(self, task_id: str, episodes: list[dict]) -> ContextAdapter:
        successes, failures = [], []
        success_count = 0
        for episode in episodes:
            info = episode["info"]
            success = bool(info.get("task_state_success", False))
            success_count += int(success)
            steps = [
                str(step["action"]).strip()
                for step in episode["trajectory"]
                if step.get("action")
            ]
            outcome = "Succeeded" if success else "Failed"
            pattern = f"{outcome} at {float(info.get('task_percent_complete', 0.0)):.0%} completion"
            if steps:
                pattern += "; observed actions: " + " -> ".join(steps[-3:])
            (successes if success else failures).append(pattern)
        success_patterns = tuple(dict.fromkeys(successes))[:self.max_patterns]
        failure_patterns = tuple(dict.fromkeys(failures))[:self.max_patterns]
        description = episodes[0]["instruction"]
        context = [
            "PARTNR skill guidance learned from observed episodes.",
            f"Task: {description}",
            f"Observed success: {success_count}/{len(episodes)} episodes.",
        ]
        if success_patterns:
            context.extend(["Successful execution evidence:", *success_patterns])
        if failure_patterns:
            context.extend(["Failure evidence for planning corrections:", *failure_patterns])
        return ContextAdapter(
            task_id, description, "\n".join(context), success_patterns, failure_patterns,
        )
