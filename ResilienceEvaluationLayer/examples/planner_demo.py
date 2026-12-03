"""Baseline PARTNR Hydra entry point using the shared episode runtime."""
import hydra
from omegaconf import DictConfig

from habitat_llm.examples.run_planner import run
from habitat_llm.evaluation.experiments.execution.session import (
    get_output_file,
    save_exception_message,
    save_success_message,
    write_config,
    write_to_csv,
)

__all__ = ["run", "run_eval", "run_planner", "get_output_file", "save_exception_message",
           "save_success_message", "write_config", "write_to_csv"]


@hydra.main(config_path="../conf", config_name="examples/planner_multi_agent_demo_config", version_base=None)
def run_eval(config: DictConfig):
    return run(config)


def run_planner(config, dataset=None, conn=None):
    from habitat_llm.evaluation.experiments.execution.episode_runtime import run_planner as execute

    return execute(config, dataset, conn=conn)


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    run_eval()
