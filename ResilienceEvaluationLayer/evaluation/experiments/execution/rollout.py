"""Isolated rollout preparation, process execution and worker CLI."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence
import json
import logging
import threading

from habitat_llm.config_redaction import redacted_config_yaml
from habitat_llm.evaluation.perturbation import PerturbationSpec, derive_run_seed
from habitat_llm.evaluation.exports.tables import read_csv_rows
from omegaconf import DictConfig, OmegaConf

from habitat_llm.evaluation.exports.io import (write_json)
from habitat_llm.evaluation.experiments.configuration import (inject_baseline_path, spec_output_dir)

logger = logging.getLogger(__name__)
_ROLLOUT_CONFIG_LOCK = threading.Lock()


def prepare_rollout_config(
    config: DictConfig,
    spec: PerturbationSpec,
    run_dir: Path,
    *,
    baseline_path: Optional[Path] = None,
    seed: int = 47668090,
    episode_ids: Optional[Sequence[Any]] = None,
) -> DictConfig:
    """Prepare a private worker config and validate it before creating artifacts."""
    import copy

    cfg = copy.deepcopy(config)
    run_seed = derive_run_seed(seed, spec.seed)
    run_dir = Path(run_dir).expanduser().resolve()

    OmegaConf.set_struct(cfg, False)
    for section in ("paths", "evaluation"):
        if cfg.get(section) is None:
            cfg[section] = OmegaConf.create({})
        if not OmegaConf.is_dict(cfg[section]):
            raise TypeError(f"Rollout configuration `{section}` must be a mapping")
    cfg.paths.epi_result_file_path = str(run_dir / "episode_metrics.csv")
    cfg.paths.run_result_file_path = str(run_dir / "run_result_log.csv")
    cfg.paths.end_result_file_path = str(run_dir / "end_result_log.csv")
    cfg.paths.results_dir = str(run_dir)
    if baseline_path is not None:
        inject_baseline_path(cfg, baseline_path)
    runtime_extras = dict(spec.extras)
    bank_path = runtime_extras.get("bank_path")
    if bank_path not in (None, ""):
        resolved_bank_path = Path(str(bank_path)).expanduser()
        if not resolved_bank_path.is_absolute():
            resolved_bank_path = (Path.cwd() / resolved_bank_path).resolve()
        runtime_extras["bank_path"] = str(resolved_bank_path)
    cfg.evaluation.runtime_perturbation = OmegaConf.create(
        {
            "kind": spec.kind,
            "seed": int(spec.seed),
            "intensity": float(spec.intensity),
            "extras": runtime_extras,
            "run_seed": int(run_seed),
        }
    )
    cfg.evaluation.runtime_perturbation_seed = int(spec.seed)
    cfg.evaluation.runtime_run_seed = int(run_seed)
    # Resilience workers keep metric-relevant planner events in memory. Rich
    # state around replans is emitted by Critic under <worker>/analyze instead
    # of retaining full WorldGraph snapshots and per-sim-step planner payloads.
    cfg.evaluation.planner_history_mode = "replan_window"
    cfg.evaluation.retain_action_history_world_graph = False
    cfg.evaluation.log_detailed_traces = False
    cfg.num_proc = 1
    if episode_ids is not None:
        for key in (
            "episode_indices",
            "evolve_episode_indices",
            "evolve_episode_ids",
            "start_index",
            "end_index",
        ):
            if cfg.get(key, None) is not None:
                del cfg[key]
        cfg.episode_ids = [str(episode_id) for episode_id in episode_ids]
    if cfg.evaluation.get("critic") is not None:
        # Eq. (5) is a trajectory average, so sparse top-k audit exports are
        # insufficient for formal Stability. Keep one state row per transition.
        cfg.evaluation.critic.analysis_export_minimal_schema = True
        cfg.evaluation.critic.analysis_export_full_trajectory = True
        cfg.evaluation.critic.analysis_export_record_mode = "state_only"

    return cfg


def rollout_one_spec(
    config: DictConfig,
    spec: PerturbationSpec,
    resilience_output_dir: Path,
    baseline_path: Optional[Path] = None,
    seed: int = 47668090,
    episode_ids: Optional[Sequence[Any]] = None,
    worker_dir: Optional[Path] = None,
) -> Path:
    """Run one episode shard in a process that owns its simulator resources."""
    import subprocess
    import sys

    run_dir = (
        Path(worker_dir)
        if worker_dir is not None
        else spec_output_dir(resilience_output_dir, spec)
    ).expanduser().resolve()
    cfg = prepare_rollout_config(
        config,
        spec,
        run_dir,
        baseline_path=baseline_path,
        seed=seed,
        episode_ids=episode_ids,
    )
    run_seed = int(cfg.evaluation.runtime_run_seed)

    from habitat_llm.utils import fix_config, setup_config

    run_dir.mkdir(parents=True, exist_ok=True)

    # setup_config registers Hydra plugins and seeds process-global RNGs. Keep
    # that short preparation section serialized; only the isolated subprocess
    # execution itself runs concurrently.
    with _ROLLOUT_CONFIG_LOCK:
        fix_config(cfg)
        cfg = setup_config(cfg, run_seed)

        # Serialize the fully-resolved config so the subprocess can load it
        # without relying on Hydra argument reconstruction.
        spec_config_path = run_dir / "_resolved_config.yaml"
        OmegaConf.set_struct(cfg, False)
        with open(spec_config_path, "w", encoding="utf-8") as handle:
            handle.write(
                redacted_config_yaml(cfg, resolve=True, replacement=None)
            )
        OmegaConf.set_struct(cfg, True)

    csv_output_path = Path(str(cfg.paths.epi_result_file_path))

    logger.info(
        "[resilience] Launching subprocess for spec %s -> %s",
        spec.tag(),
        run_dir,
    )

    # Launch a child process that loads the config and runs run_planner.
    # Using the module entry point avoids Hydra re-initialization issues.
    child_cmd = [
        sys.executable,
        "-m",
        "habitat_llm.evaluation.experiments.execution.rollout",
        "--spec-config",
        str(spec_config_path),
        "--resource-usage",
        str(run_dir / "resource_usage.json"),
    ]
    worker_log_path = run_dir / "worker.log"
    with open(worker_log_path, "w", encoding="utf-8") as worker_log:
        result = subprocess.run(
            child_cmd,
            check=False,
            stdout=worker_log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode != 0:
        resource_usage_path = run_dir / "resource_usage.json"
        worker_error = ""
        if resource_usage_path.is_file():
            try:
                resource_usage = json.loads(
                    resource_usage_path.read_text(encoding="utf-8")
                )
                worker_error = str(resource_usage.get("error") or "")
            except (OSError, json.JSONDecodeError):
                worker_error = ""
        worker_log_tail = ""
        try:
            log_lines = worker_log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            worker_log_tail = "\n".join(log_lines[-40:])
        except OSError:
            worker_log_tail = ""
        raise RuntimeError(
            f"Subprocess for spec {spec.tag()} exited with code "
            f"{result.returncode}"
            + (f": {worker_error}" if worker_error else "")
            + (
                f". Worker log tail:\n{worker_log_tail}"
                if worker_log_tail
                else ""
            )
            + f". Check {worker_log_path}"
        )

    if not csv_output_path.exists():
        raise RuntimeError(
            f"Subprocess for spec {spec.tag()} completed without "
            f"episode metrics: {csv_output_path}"
        )

    return csv_output_path


def validate_rollout_metrics(
    rows: Sequence[Mapping[str, Any]],
    episode_ids: Sequence[Any],
    *,
    num_runs_per_episode: int,
) -> None:
    """Require exactly one evidence row for every requested episode and run."""
    if num_runs_per_episode < 1 or len(episode_ids) < 1:
        raise ValueError("Rollout design requires episodes and a positive run count")
    expected_counts = Counter(
        (str(episode_id), str(run_id))
        for episode_id in episode_ids
        for run_id in range(num_runs_per_episode)
    )
    written_counts = Counter(
        (str(row.get("episode_id", "")), str(row.get("run_id", "")))
        for row in rows
    )
    missing = sorted(expected_counts - written_counts)
    duplicate = sorted(
        key
        for key, count in written_counts.items()
        if key in expected_counts and count > expected_counts[key]
    )
    unexpected = sorted(written_counts.keys() - expected_counts.keys())
    if missing or duplicate or unexpected:
        raise RuntimeError(
            "Episode metrics must match the requested rollout design; "
            f"missing={missing}, duplicate={duplicate}, unexpected={unexpected}"
        )


def _subprocess_rollout_spec_entry() -> None:
    """Child-process entry point invoked by :func:`rollout_one_spec`.

    Usage::

        python -m habitat_llm.evaluation.experiments.execution.rollout \
            --spec-config /path/to/_resolved_config.yaml

    The function loads the serialized config, creates the dataset, and runs
    ``run_planner.run_planner`` exactly once.  When this process
    exits, the OS reclaims *all* native memory.
    """
    import argparse
    import os
    import sys

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    parser = argparse.ArgumentParser(
        description="Subprocess worker for resilience spec rollout"
    )
    parser.add_argument(
        "--spec-config",
        required=True,
        help="Path to the resolved YAML config for this spec.",
    )
    parser.add_argument(
        "--resource-usage",
        required=False,
        help="Path for worker resource-usage JSON.",
    )
    args = parser.parse_args()

    config_path = Path(args.spec_config)
    if not config_path.exists():
        print(f"[resilience-worker] Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    import platform
    import time
    import traceback

    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    exit_code = 0
    error: Optional[str] = None
    error_traceback: Optional[str] = None
    cfg: Optional[DictConfig] = None
    episode_ids: List[str] = []
    try:
        cfg = OmegaConf.load(config_path)
        OmegaConf.set_struct(cfg, False)
        cfg.num_proc = 1
        # A resilience worker represents an exact experimental cell.  It must
        # surface the first episode failure instead of continuing to an empty
        # aggregate that hides the original exception.
        cfg.fail_on_episode_error = True

        from habitat_llm.agent.env.dataset import CollaborationDatasetV0
        from habitat_llm.evaluation.experiments.execution import (episode_runtime as base_runner)

        dataset = CollaborationDatasetV0(cfg.habitat.dataset)
        dataset = base_runner._select_episode_subset(dataset, cfg)
        episode_ids = [str(episode.episode_id) for episode in dataset.episodes]

        logger.info(
            "[resilience-worker] Starting run_planner with %d episodes -> %s",
            len(dataset.episodes),
            cfg.paths.results_dir,
        )
        base_runner.run_planner(cfg, dataset)
        metrics_path = Path(str(cfg.paths.epi_result_file_path))
        if not metrics_path.is_file():
            raise RuntimeError(f"episode metrics were not written: {metrics_path}")
        written_rows = list(read_csv_rows(metrics_path))
        validate_rollout_metrics(
            written_rows,
            episode_ids,
            num_runs_per_episode=int(cfg.get("num_runs_per_episode", 1)),
        )
        logger.info("[resilience-worker] run_planner completed.")
    except Exception as exc:
        exit_code = 1
        error = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()
        logger.exception("[resilience-worker] rollout failed")
    finally:
        peak_rss_gb: Optional[float] = None
        try:
            import resource

            peak_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if platform.system() == "Darwin":
                peak_rss_gb = peak_rss / (1024.0**3)
            else:
                peak_rss_gb = peak_rss / (1024.0**2)
        except (ImportError, OSError, ValueError):
            pass

        runtime_perturbation: Mapping[str, Any] = {}
        if cfg is not None:
            raw_spec = OmegaConf.select(cfg, "evaluation.runtime_perturbation")
            if raw_spec is not None:
                converted = OmegaConf.to_container(raw_spec, resolve=True)
                if isinstance(converted, Mapping):
                    runtime_perturbation = converted
        usage_path = (
            Path(args.resource_usage)
            if args.resource_usage
            else config_path.parent / "resource_usage.json"
        )
        write_json(
            usage_path,
            {
                "pid": os.getpid(),
                "episode_ids": episode_ids,
                "spec": dict(runtime_perturbation),
                "started_at": started_at.isoformat(),
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": time.monotonic() - started_monotonic,
                "exit_code": exit_code,
                "peak_rss_gb": peak_rss_gb,
                "error": error,
                "traceback": error_traceback,
            },
        )

    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    _subprocess_rollout_spec_entry()
