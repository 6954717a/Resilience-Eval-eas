"""Configuration-selected comparison runs over the common PARTNR lifecycle."""
from importlib import import_module
import logging
from habitat_llm.evaluation.contracts.runtime import ExperimentExecutor


EXECUTORS = {
    "episodes": ("habitat_llm.evaluation.experiments.execution.episode_runtime", "run"),
    "clare_epochs": ("habitat_llm.evaluation.experiments.execution.continual", "run_clare"),
    "context_epochs": ("habitat_llm.evaluation.experiments.execution.continual", "run_evolve"),
}


def run(config):
    comparison = config.get("comparison", {})
    method = str(comparison.get("method", "")).strip()
    lifecycle = str(comparison.get("lifecycle", "")).strip()
    if not method:
        raise ValueError("Configure comparison.method through a compared baseline profile.")
    if lifecycle not in EXECUTORS:
        raise ValueError(f"Unknown comparison.lifecycle {lifecycle!r}; choose {sorted(EXECUTORS)}.")
    if lifecycle.endswith("epochs"):
        if int(config.get("num_proc", 1)) != 1:
            raise ValueError("Epoch comparison runs require num_proc=1 to preserve learning order.")
        if config.get("episode_indices") is None and config.get("episode_ids") is None:
            raise ValueError("Epoch comparison runs require episode_indices or episode_ids.")
    module_name, function_name = EXECUTORS[lifecycle]
    logging.getLogger(__name__).info("Comparison baseline %s: %s", method, lifecycle)
    execute: ExperimentExecutor = getattr(import_module(module_name), function_name)
    return execute(config)
