"""PARTNR verify_episodes entry point backed by the shared implementation."""
from habitat_llm.examples.run_verify_episodes import (
    main as run_eval,
    run,
    write_to_csv,
    compute_stats,
    get_output_file,
    process_success,
    process_error,
    run_verifier,
)

__all__ = ['run_eval', 'run', 'write_to_csv', 'compute_stats', 'get_output_file', 'process_success', 'process_error', 'run_verifier']


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    run_eval()
