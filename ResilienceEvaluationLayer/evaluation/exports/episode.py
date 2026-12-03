"""Publish an already computed episode analysis using explicit identities."""
from __future__ import annotations

from pathlib import Path

from habitat_llm.evaluation.exports.critic import CriticEpisodeExporter
from habitat_llm.evaluation.exports.io import write_json
from habitat_llm.evaluation.reporting import primary_display_items


def export_episode_analysis(result, *, output_dir, episode_id, episode_filename,
                            critic_config=None, log_critic_stats=True):
    """Return paths only after successful publication; keep input results intact."""
    episode_id = str(episode_id)
    paths = {}
    identity = {"episode_id": episode_id, "episode_filename": episode_filename}
    def publish(directory, filename, payload):
        path = Path(output_dir) / "analyses" / directory / filename
        write_json(path, payload)
        return str(path)

    for dimension in ("rebound", "stability"):
        metrics = getattr(result.metrics, dimension)
        if metrics is not None:
            paths[f"{dimension}_metrics_path"] = publish(
                dimension, f"{dimension}_metrics-episode_{episode_id}_{episode_filename}.json",
                {**identity, **_dimension_payload(dimension, metrics)},
            )
    paths["resilience_summary_path"] = publish(
        "resilience_summary", f"resilience_primary-episode_{episode_id}_{episode_filename}.json",
        {**identity, "primary_metrics": dict(primary_display_items(result.summary)),
         "diagnostic_directories": {"rebound": "../rebound", "stability": "../stability"}},
    )
    if result.method_metrics:
        paths["method_metrics_path"] = publish(
            "methods", f"{episode_filename}.json", {"planners": result.method_metrics},
        )
    critic_paths = {}
    if result.critic_result is not None:
        config = dict(critic_config or {})
        config.setdefault("runner_output_dir", output_dir)
        config.setdefault("analysis_save_dir", str(Path(output_dir) / "analyses"))
        critic_paths = CriticEpisodeExporter(config).export(result.critic_result)
        paths.update(critic_paths)
    if log_critic_stats and result.critic_stats:
        paths["critic_stats_path"] = publish(
            "critic", f"critic_stats-episode_{episode_id}_{episode_filename}.json",
            {**identity, "critic_stats": {**result.critic_stats, **critic_paths}},
        )
    if result.adca:
        paths["adca_analysis_path"] = publish(
            "adca", f"adca_analysis-episode_{episode_id}_{episode_filename}.json",
            {**identity, **result.instructions, "adca_result": result.adca},
        )
    return paths


def _dimension_payload(dimension, metrics):
    summary_fields = {
        "rebound": ("b_epi", "mttr", "mtbf", "recovery_ratio", "total_failures"),
        "stability": ("episode_proxy", "value_variance", "value_delta_variance", "n_replan", "p_cbf"),
    }
    payload = {
        f"{dimension}_metrics": metrics.to_dict(),
        "summary": {key: getattr(metrics, key) for key in summary_fields[dimension]},
    }
    if dimension == "stability":
        payload["metadata"] = {
            "episode_proxy_source": metrics.episode_proxy_source,
            "formal_beta_scope": "postprocess_clean_perturbation_neighborhood",
        }
    return payload
