"""Translate the PARTNR EnvironmentInterface into the evaluation runtime contract."""
from __future__ import annotations

from typing import Any, Sequence
from habitat_llm.evaluation.contracts.runtime import Episode


class PartnrRuntime:
    def __init__(self, environment_interface: Any):
        self.environment_interface = environment_interface

    @property
    def _habitat(self):
        # PARTNR -> Habitat Baselines wrappers -> Habitat environment.
        return self.environment_interface.env.env.env._env

    @property
    def current_episode(self) -> Episode:
        return self._habitat.current_episode

    @property
    def episodes(self) -> Sequence[Episode]:
        return self._habitat.episodes

    @property
    def max_episode_steps(self) -> int:
        return self._habitat._max_episode_steps

    def select_episodes(self, episodes: Sequence[Episode]) -> None:
        self._habitat.episodes = list(episodes)

    def step(self, actions):
        # PARTNR owns action translation and world-graph updates; Habitat owns
        # task transitions and invokes Habitat-Sim through its simulator backend.
        return self.environment_interface.step(actions)

    def refresh_task_metrics(self, info: dict, names: Sequence[str] | None = None) -> None:
        environment = self._habitat
        measures = environment.task.measurements.measures
        names = names or ("auto_eval_proposition_tracker", "task_percent_complete", "task_state_success")
        for name in names:
            if name in measures:
                measures[name].update_metric(task=environment.task, episode=environment.current_episode)
        for name in names:
            if name in measures:
                info[name] = measures[name].get_metric()

    def reset(self) -> None:
        self.environment_interface.reset_environment()

    def close(self) -> None:
        self.environment_interface.env.close()
