"""Public expq2 outer experiment entry point."""

import logging
import os

import hydra
from omegaconf import DictConfig


def run(config: DictConfig):
    """Execute an already composed configuration."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from habitat_llm.evaluation.experiments.execution.parallel_suites import (run as run_experiment)

    return run_experiment(config)


@hydra.main(config_path="../conf", config_name="experiments/expq2_outer", version_base=None)
def main(config: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config)


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    main()
