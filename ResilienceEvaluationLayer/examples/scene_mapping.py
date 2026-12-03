"""PARTNR scene_mapping entry point backed by the shared implementation."""
from habitat_llm.examples.run_scene_mapping import (
    main as run_planner,
    run,
)

__all__ = ['run_planner', 'run']


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    run_planner()
