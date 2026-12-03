"""Public expq2 inner experiment entry point."""

import logging
import os

import hydra
from omegaconf import DictConfig


def run(config: DictConfig):
    """Execute an already composed configuration."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from habitat_llm.evaluation.experiments.suites import run_named_suite

    return run_named_suite(config, "expq2_inner")


@hydra.main(config_path="../conf", config_name="experiments/expq2_inner", version_base=None)
def main(config: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config)


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    main()
