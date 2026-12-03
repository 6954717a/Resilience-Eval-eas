"""PARTNR skill_runner entry point backed by the shared implementation."""
from habitat_llm.examples.run_skills import (
    main as run_skills,
    run,
)

__all__ = ['run_skills', 'run']


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    run_skills()
