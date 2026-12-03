"""Run a configured PARTNR comparison baseline through its experiment lifecycle."""
import logging
import os

import hydra
from omegaconf import DictConfig


def run(config: DictConfig):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from habitat_llm.evaluation.experiments.compared import run as run_comparison

    return run_comparison(config)


@hydra.main(config_path="../conf", config_name="experiments/compared", version_base=None)
def main(config: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(config)


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    main()
