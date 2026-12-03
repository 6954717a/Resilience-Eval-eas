# Evaluation entry points

Project experiment entries are named `run_<purpose>.py`. Their `main(config)` composes Hydra
configuration and calls `run(config)`. Python callers can pass an already composed
configuration directly to `run`. Experiment orchestration and episode lifecycle
live in `evaluation/experiments/`; result publication lives in `evaluation/exports/`.

PARTNR's public entry names remain available: `planner_demo`, `skill_runner`,
`scene_mapping`, `verify_episodes`, and `fix_episode_placements`. They share the
current implementations, including Hydra configuration and episode execution.
`example_utils` and the three original evaluation runner module paths also remain
importable. For a baseline PARTNR run, use:

```bash
python -m habitat_llm.examples.planner_demo --config-name baselines/heuristic_full_obs.yaml
```

| Entry point | Purpose | Default configuration |
| --- | --- | --- |
| `run_planner` | Standard planner evaluation with isolated episode workers | `examples/planner_multi_agent_demo_config` |
| `run_resilience` | Perturbation, seed, StageBaseline and resilience evaluation | `baselines/qwen3_centralized_zero_shot_react_summary_vllm_state` |
| `run_compared` | Configured comparison baseline with episode or epoch lifecycle | `experiments/compared` |
| `run_expq1` | Metric validity suite | `experiments/expq1` |
| `run_expq2_inner` | Internal-state stress suite | `experiments/expq2_inner` |
| `run_expq2_outer` | External stress suite, including parallel episode shards | `experiments/expq2_outer` |
| `run_expq3` | Metric-guided optimization suite | `experiments/expq3` |
| `run_skills` | Interactive oracle-skill execution | `examples/skill_runner_default_config` |
| `run_scene_mapping` | RGB-D trajectory recording for scene maps | `examples/single_agent_scene_mapping` |
| `run_verify_episodes` | Dataset verification | `examples/planner_multi_agent_demo_config` |
| `run_fix_episode_placements` | Placement validation and repair | `examples/skill_runner_default_config` |

```bash
python -m habitat_llm.examples.run_planner \
  --config-name examples/planner_multi_agent_demo_config.yaml

python -m habitat_llm.examples.run_resilience \
  --config-name experiments/resilience_joint_qwen35.yaml

python -m habitat_llm.examples.run_expq2_outer num_proc=2

python -m habitat_llm.examples.run_compared compared=saycan

python -m habitat_llm.examples.run_compared compared=clare \
  num_proc=1 +episode_indices=[0,1,2] evolve_demo.epochs=4
```

`run_compared compared=evolve` and `run_compared compared=clare` require an explicit episode selection and `num_proc=1`
to preserve learning order. Select episodes with `episode_indices` or `episode_ids`.
Each selected episode runs once per epoch.

The unified `run_expq2_outer` uses `num_proc` to select sequential execution or the
parallel suite worker path. The former separate `_mp` launcher is retired. Parallel
suite options retain the `expq2_outer_mp` configuration section.

Scene mapping accepts dataset, sensor, trajectory and episode settings through
Hydra. Set the actual dataset path and enable the desired trajectory sensors in
configuration. Generated outputs belong in the configured results directory.

Validate one episode with reporting-only placement checks:

```bash
HYDRA_FULL_ERROR=1 python -m habitat_llm.examples.run_fix_episode_placements \
  hydra.run.dir=. \
  +validator_episode_indices=[0] \
  +validator_operations=[ep_obj_rec_inits] \
  +validator_correction_level=0
```

Project-specific `planner_demo_*` launchers are archived in Git history. The base
PARTNR `planner_demo` remains supported. `evaluation.experiments.execution.episode_runtime`
provides the shared simulation loop; `evaluation.experiments.execution.rollout` owns the
internal subprocess CLI and resource evidence.
