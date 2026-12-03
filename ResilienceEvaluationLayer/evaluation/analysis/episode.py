#!/usr/bin/env python3

"""
Compute episode metrics and optional ADCA analysis from recorded evidence.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf

from habitat_llm.evaluation.critic.judges.adca_analyzer import (ADCAAnalyzer)
from habitat_llm.evaluation.monitors import MonitorRegistry, SafetyMonitor

# Import dimension-based metrics modules
from habitat_llm.evaluation.metrics import ReboundCollector, StabilityCollector
from habitat_llm.evaluation.analysis.methods.reporting import (collect_method_metrics)

# Import MetricsAggregator from core
from habitat_llm.evaluation.analysis.collection import (MetricsAggregator)

from habitat_llm.evaluation.stage_baseline.provider import StageBaselineProvider
from habitat_llm.evaluation.metrics.rebound.episode_evaluator import ReboundEpisodeEvaluator
from habitat_llm.evaluation.analysis.collection import (EpisodeMetrics)
from habitat_llm.evaluation.recording.trajectory import (CriticEpisodeResult)

logger = logging.getLogger(__name__)


@dataclass
class EpisodeAnalysis:
    metrics: EpisodeMetrics
    summary: dict
    method_metrics: dict
    critic_stats: dict
    critic_result: Optional[CriticEpisodeResult]
    adca: dict = field(default_factory=dict)
    instructions: dict = field(default_factory=dict)


class EvaluationAnalysisCoordinator:
    """
    Collect monitor evidence and produce a completed episode analysis.
    """

    def __init__(self, evaluation_runner_config: Any, env_interface: Any):
        self.evaluation_runner_config = evaluation_runner_config
        self.env_interface = env_interface
        self.adca_analyzer = self._initialize_adca_analyzer()
        safety_config = {}
        if hasattr(self.evaluation_runner_config, "safety_monitor"):
            safety_config = OmegaConf.to_container(
                self.evaluation_runner_config.safety_monitor,
                resolve=True,
            )
        self.monitors = MonitorRegistry(
            {"safety": SafetyMonitor(safety_config)}
        )
        # Compatibility alias for integrations that still access the concrete
        # monitor. New collectors consume immutable summary snapshots instead.
        self.safety_monitor = self.monitors.require("safety")

        # Runtime collectors. Formal beta and GE are computed only after the
        # clean/perturbed neighborhood and stress grid have been assembled.
        metrics_config = self._get_metrics_config()
        self.rebound_collector = ReboundCollector(metrics_config.get("rebound", {}))
        self.stability_collector = StabilityCollector(metrics_config.get("stability", {}))

        self.metrics_aggregator = MetricsAggregator(
            rebound_collector=self.rebound_collector,
            stability_collector=self.stability_collector,
            config=metrics_config,
        )

        self.baseline_provider = StageBaselineProvider(
            evaluation_runner_config, getattr(env_interface, "conf", None)
        )
        self.rebound_evaluator = ReboundEpisodeEvaluator(
            self.rebound_collector, self.baseline_provider
        )

    def reset(self) -> None:
        self.monitors.reset()

    def update_step_health_metrics(
        self,
        *,
        planner_info: Dict[str, Any],
        agent_collisions: Dict[int, bool],
        critic: Optional[Any] = None,
    ) -> None:
        safety_step_data = {
            "agent_collisions": agent_collisions,
            "collision_scope": planner_info.get("agent_collision_scope", ""),
        }
        # Distance evidence is optional and currently not produced by every
        # Habitat sensor stack.  Forward it when a runtime integration supplies
        # it; SafetyMonitor records an explicit collision-only scope otherwise.
        if planner_info.get("min_obstacle_dist") not in (None, ""):
            safety_step_data["min_obstacle_dist"] = planner_info[
                "min_obstacle_dist"
            ]
        monitor_updates = self.monitors.update_all(
            {"safety": safety_step_data}
        )
        planner_info.update(monitor_updates.get("safety", {}))

        if critic is not None:
            planner_info["value_function_variance"] = critic.compute_value_variance(
                window=10
            )

    def _get_metrics_config(self) -> Dict[str, Any]:
        """
        Extract metrics configuration with legacy mapping support.

        Returns:
            Dictionary with metrics config for each dimension
        """
        config = OmegaConf.to_container(self.evaluation_runner_config, resolve=True)

        metrics_config = dict(config.get("metrics") or {})
        metrics_config.setdefault("rebound", {"enabled": True, "gamma": 2.0})
        metrics_config.setdefault(
            "stability", {"enabled": True, "use_saycan_scores": False}
        )

        root = getattr(self.env_interface, "conf", None)
        resilience_cfg = (
            OmegaConf.select(root, "resilience", default=None)
            or OmegaConf.select(root, "evaluation.resilience", default=None)
        )
        if resilience_cfg is not None:
            materialized = OmegaConf.to_container(resilience_cfg, resolve=True)
            if isinstance(materialized, dict):
                metrics_config["rebound"]["c_rec"] = dict(
                    materialized.get("c_rec") or {}
                )
                metrics_config["stability"].update(
                    dict(materialized.get("stability") or {})
                )

        return metrics_config

    def _initialize_adca_analyzer(self) -> Optional[ADCAAnalyzer]:
        adca_enabled = OmegaConf.select(
            self.evaluation_runner_config, "adca.enabled", default=False
        )
        logger.info("Checking ADCA configuration: enabled=%s", adca_enabled)
        if not adca_enabled:
            return None

        llm_client = None
        llm_base_url = OmegaConf.select(
            self.evaluation_runner_config, "adca.llm_base_url", default=None
        )
        llm_api_key = OmegaConf.select(
            self.evaluation_runner_config, "adca.llm_api_key", default=None
        )
        adca_config_obj = getattr(self.evaluation_runner_config, "adca", None)
        adca_config = (
            OmegaConf.to_container(adca_config_obj, resolve=True)
            if adca_config_obj
            else {}
        )

        api_key_status = "set" if llm_api_key else "not set"
        env_key_status = "set" if os.environ.get("OPENAI_API_KEY") else "not set"
        logger.info(
            "ADCA config values: llm_base_url=%s, llm_api_key=%s",
            llm_base_url,
            api_key_status,
        )
        logger.info("Environment OPENAI_API_KEY: %s", env_key_status)

        if llm_base_url or llm_api_key:
            try:
                from openai import OpenAI

                api_key = llm_api_key or os.environ.get("OPENAI_API_KEY") or "dummy"
                if llm_base_url:
                    llm_client = OpenAI(base_url=llm_base_url, api_key=api_key)
                    logger.info(
                        "Created custom ADCA LLM client with base_url=%s",
                        llm_base_url,
                    )
                else:
                    logger.warning(
                        "ADCA config missing llm_base_url. llm_api_key=%s",
                        api_key_status,
                    )
            except Exception as exc:
                logger.error("Failed to create custom ADCA LLM client: %s", exc)
        else:
            logger.warning(
                "ADCA config missing both llm_base_url and llm_api_key. "
                "llm_base_url=%s, llm_api_key=%s",
                llm_base_url,
                api_key_status,
            )

        if llm_client is None and self.env_interface is not None and hasattr(
            self.env_interface, "llm_client"
        ):
            llm_client = self.env_interface.llm_client
            logger.info("Using env_interface LLM client for ADCA")

        if llm_client is None:
            logger.warning("ADCA enabled but no LLM client found")
            return None

        try:
            analyzer = ADCAAnalyzer(llm_client, adca_config)
            logger.info("ADCA Analyzer initialized successfully")
            return analyzer
        except Exception as exc:
            logger.error("Failed to initialize ADCA Analyzer: %s", exc)
            return None

    def construct_adca_trajectory(self) -> List[Dict[str, str]]:
        all_actions = []
        for _, history in self.env_interface.agent_action_history.items():
            all_actions.extend(history)
        all_actions.sort(key=lambda elem: elem.timestamp)

        trajectory = []
        for elem in all_actions:
            action_content = elem.to_string()
            trajectory.append(
                {
                    "action": f"Agent {elem.agent_uid}: {action_content}",
                    "observation": elem.response if elem.response else "",
                }
            )
        return trajectory

    def collect_episode_analysis(
        self, *, current_instruction: str, planner: Any,
        planner_infos: List[Dict[str, Any]], info: Dict[str, Any],
        canonical_instruction: Optional[str] = None,
        policy_instruction: Optional[str] = None, critic: Optional[Any] = None,
    ) -> EpisodeAnalysis:
        """Compute single-episode evidence for the later neighborhood/GE analysis."""
        metrics = self.metrics_aggregator.collect_episode_metrics(
            planner=planner, planner_infos=planner_infos, critic=critic,
            total_steps=info.get("total_step_count", 0),
            monitor_registry=self.monitors, info=info,
        )
        self.rebound_evaluator.evaluate(
            episode_metrics=metrics, planner_infos=planner_infos, info=info,
        )
        summary = self.metrics_aggregator.get_csv_summary(metrics)
        critic_stats = critic.get_statistics() if critic is not None else {}
        policy = policy_instruction or current_instruction
        canonical = canonical_instruction or policy
        result = EpisodeAnalysis(
            metrics=metrics, summary=summary,
            method_metrics=collect_method_metrics(planner, planner_infos),
            critic_stats=critic_stats,
            critic_result=critic.last_episode_result if critic is not None else None,
            instructions={"task_instruction": policy, "policy_instruction": policy,
                          "canonical_instruction": canonical, "reward_instruction": canonical},
        )
        if self.adca_analyzer is not None:
            try:
                result.adca = self.adca_analyzer.analyze(
                    self.construct_adca_trajectory(),
                    1.0 if info.get("task_state_success", 0.0) > 0.5 else 0.0,
                    policy,
                ) or {}
            except Exception as exc:
                logger.error("ADCA analysis failed: %s", exc)
        return result
