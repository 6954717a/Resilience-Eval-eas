"""PARTNR fix_episode_placements entry point backed by the shared implementation."""
from habitat_llm.examples.run_fix_episode_placements import (
    main as fix_episode_placements,
    run,
    to_str_csv,
    export_results_csv,
    draw_receptacles,
    dbv_with_relevant_recs,
    try_resnap,
    update_obj_ep_state_and_save,
    fix_placement,
    correct_obj_rec_inits,
)

__all__ = ['fix_episode_placements', 'run', 'to_str_csv', 'export_results_csv', 'draw_receptacles', 'dbv_with_relevant_recs', 'try_resnap', 'update_obj_ep_state_and_save', 'fix_placement', 'correct_obj_rec_inits']


if __name__ == "__main__":
    from habitat_llm.evaluation.experiments.configuration import register_hydra_configuration

    register_hydra_configuration()
    fix_episode_placements()
