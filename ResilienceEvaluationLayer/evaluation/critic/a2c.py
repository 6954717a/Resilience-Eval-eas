"""
Critic module for A2C (Advantage Actor-Critic) framework.
Provides interfaces and implementations for state evaluation and advantage estimation.

Extended with neural network-based value function approximation.
"""

from habitat_llm.evaluation.runtime.partnr import PartnrRuntime

from habitat_llm.evaluation.critic.networks.configuration import (normalize_state_encoder_config)

from habitat_llm.evaluation.recording import (snapshots as critic_records)
from habitat_llm.evaluation.recording.trajectory import (
    CriticEpisodeRecorder,
    CriticEpisodeResult,
    FocusSelection,
    build_offline_trajectory,
)

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from habitat_llm.evaluation.contracts.tasks import (infer_task_family)
from habitat_llm.evaluation.critic.networks import (StateEncoder, ValueNetwork)
from habitat_llm.evaluation.critic.gae import (compute_gae)
from habitat_llm.evaluation.critic.judges import (LLMRewardShaper, LLMOfflineAnalyzer)

logger = logging.getLogger(__name__)

class BaseCritic(ABC):
    """
    Abstract base class for Critics.
    """

    def __init__(self, config: Dict[str, Any], env_interface: Any = None):
        """
        Initialize the Critic.

        :param config: Configuration dictionary for the critic.
        :param env_interface: Optional reference to the environment interface.
        """
        self.config = config
        self.env_interface = env_interface

    @abstractmethod
    def evaluate(self, state: Any, action: Any) -> float:
        """
        Evaluate a state or state-action pair.

        :param state: The current state (observations).
        :param action: The action taken (optional).
        :return: A scalar value/score (e.g., Value function V(s) or Q-value Q(s,a)).
        """
        pass

    @abstractmethod
    def update(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
        info: Dict[str, Any]
    ) -> None:
        """
        Update the critic's internal model based on a transition.

        :param state: The state before the action.
        :param action: The action taken.
        :param reward: The reward received.
        :param next_state: The state resulting from the action.
        :param done: Whether the episode ended.
        :param info: Additional information dictionary.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """
        Reset the critic state between episodes.
        """
        pass

class A2CCritic(BaseCritic):
    """
    Extended A2C Critic with neural network-based value function approximation.

    Features:
    - StateEncoder: Encodes world_state_dict into fixed-dimensional vectors
    - ValueNetwork: Neural network for V(s) estimation
    - GAE: Generalized Advantage Estimation for advantage calculation
    - LLM Integration: Optional reward shaping and offline analysis
    """

    def __init__(self, config: Dict[str, Any], env_interface: Any = None):
        super().__init__(config, env_interface)

        # Core parameters
        self.gamma = self.config.get("gamma", 0.99)
        self.gae_lambda = self.config.get("gae_lambda", 0.95)
        self.n_step = self.config.get("n_step", 5)

        # Device configuration
        self.device = self.config.get("device", "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        self.phase = str(self.config.get("phase", "evaluation")).lower()
        if self.phase not in {"train", "training_collect", "reference", "evaluation"}:
            self.phase = "evaluation"
        self.freeze_state_encoder = bool(
            self.config.get("freeze_state_encoder", self.phase != "train")
        )
        self.update_value_network = bool(
            self.config.get("update_value_network", self.phase == "train")
        )
        self.reward_shaper_valid = bool(
            self.config.get("reward_shaper_valid", not self.config.get("use_llm_shaping", False))
        )
        self.critic_lifecycle_valid = bool(
            self.config.get("critic_lifecycle_valid", False)
        )
        self.judge_model = str(
            self.config.get("llm_model") or "unconfigured-judge"
        ).strip()
        self.initialization_seed = int(
            self.config.get("initialization_seed", 47668090)
        )

        # Initialize neural networks
        self.state_encoder_config = normalize_state_encoder_config(self.config)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.initialization_seed)
            self.state_encoder = StateEncoder(**self.state_encoder_config, device=self.device)

            self.value_network = ValueNetwork(
                state_dim=self.state_encoder_config["output_dim"],
                hidden_dims=self.config.get("value_hidden_dims", [256, 128, 64]),
                dropout_rate=self.config.get("dropout_rate", 0.1),
                device=self.device
            )
        self.inference_mode = str(
            self.config.get("inference_mode", "current")
        ).lower()
        if self.inference_mode not in {"current", "deterministic"}:
            self.inference_mode = "current"

        # Optimizer for value network
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(),
            lr=self.config.get("value_lr", 1e-3)
        )
        self.state_encoder_id = ""
        self.value_checkpoint_id = ""
        self._load_component_checkpoints()
        if self.freeze_state_encoder:
            for parameter in self.state_encoder.parameters():
                parameter.requires_grad_(False)
        if not self.update_value_network:
            for parameter in self.value_network.parameters():
                parameter.requires_grad_(False)

        # LLM components (optional)
        self.use_llm_shaping = self.config.get("use_llm_shaping", False)
        self.use_llm_offline = self.config.get("use_llm_offline", False)

        # Determine LLM client to use
        llm_client = None

        # 1. Try to create custom client from config
        llm_base_url = self.config.get("llm_base_url")
        llm_api_key = self.config.get("llm_api_key")

        if llm_base_url or llm_api_key:
            try:
                from openai import OpenAI

                # Use provided key, or fallback to env var, or empty string (some local LLMs don't need key)
                api_key = llm_api_key or os.environ.get("OPENAI_API_KEY") or "dummy"

                llm_client = OpenAI(
                    base_url=llm_base_url,
                    api_key=api_key
                )
                logger.info(f"Created custom A2C Critic LLM client with base_url={llm_base_url}")
            except ImportError:
                logger.error("openai package not installed, cannot create custom client for A2C Critic")
            except Exception as e:
                logger.error(f"Failed to create custom A2C Critic LLM client: {e}")

        # 2. Fallback to env_interface client
        if llm_client is None and env_interface and hasattr(env_interface, 'llm_client'):
            llm_client = env_interface.llm_client

        # Initialize components with the selected client
        if self.use_llm_shaping:
            if llm_client:
                self.reward_shaper = LLMRewardShaper(llm_client, self.config)
                logger.info("LLM Reward Shaper enabled")
            else:
                logger.warning("use_llm_shaping=True but no LLM client available")
                self.reward_shaper = None
        else:
            self.reward_shaper = None

        if self.use_llm_offline:
            if llm_client:
                self.offline_analyzer = LLMOfflineAnalyzer(llm_client, self.config)
                logger.info("LLM Offline Analyzer enabled")
            else:
                logger.warning("use_llm_offline=True but no LLM client available")
                self.offline_analyzer = None
        else:
            self.offline_analyzer = None

        # Buffers
        self.recorder = CriticEpisodeRecorder(FocusSelection(self.config))
        self.last_episode_result: Optional[CriticEpisodeResult] = None
        self.last_episode_value_history = []
        self.last_episode_value_delta_history = []
        self.last_episode_value_variance = 0.0
        self.last_episode_value_delta_variance = 0.0
        self.last_episode_stability_trace_summary = {}

        # Training statistics
        self.training_stats = {
            "value_loss": 0.0,
            "mean_predicted_value": 0.0,
            "mean_return": 0.0,
            "episodes_trained": 0,
            "inference_mode": self.inference_mode,
            "state_encoder_input_variant": self.state_encoder.input_variant,
            "state_encoder_context_variant": self.state_encoder.context_variant,
            "state_encoder_text_backend": getattr(
                self.state_encoder, "text_encoder_backend", "unknown"
            ),
        }

        # Checkpoint settings
        self.save_checkpoints = self.config.get("save_checkpoints", False)
        self.checkpoint_frequency = self.config.get("checkpoint_frequency", 10)
        self.checkpoint_dir = self.config.get("checkpoint_dir", "./checkpoints")

        if self.save_checkpoints:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        self._apply_execution_mode()

        logger.info(f"Initialized A2CCritic: gamma={self.gamma}, gae_lambda={self.gae_lambda}, "
                   f"device={self.device}, llm_shaping={self.use_llm_shaping}, "
                   f"inference_mode={self.inference_mode}")

    def _apply_execution_mode(self) -> None:
        if self.inference_mode == "deterministic":
            self.state_encoder.eval()
            self.value_network.eval()
        else:
            self.state_encoder.train()
            self.value_network.train()

    def _load_component_checkpoints(self) -> None:
        """Load immutable StateEncoder and ValueNetwork components from config."""

        from habitat_llm.evaluation.critic.checkpoints import (checkpoint_component_id)

        state_path = str(self.config.get("state_encoder_checkpoint") or "")
        value_path = str(self.config.get("value_checkpoint") or "")
        if state_path:
            checkpoint = torch.load(state_path, map_location=self.device)
            state_dict = checkpoint.get("state_encoder") if isinstance(checkpoint, dict) else None
            if not isinstance(state_dict, dict):
                raise ValueError(
                    f"StateEncoder checkpoint has no state_encoder weights: {state_path}"
                )
            self.state_encoder.load_state_dict(state_dict)
            self.state_encoder_id = checkpoint_component_id(
                state_path, "state_encoder"
            )
        if value_path:
            checkpoint = torch.load(value_path, map_location=self.device)
            state_dict = checkpoint.get("value_network") if isinstance(checkpoint, dict) else None
            if not isinstance(state_dict, dict):
                raise ValueError(
                    f"Value checkpoint has no value_network weights: {value_path}"
                )
            self.value_network.load_state_dict(state_dict)
            self.value_checkpoint_id = checkpoint_component_id(
                value_path, "value_network"
            )
        if bool(self.config.get("require_component_checkpoints", False)):
            if not self.state_encoder_id or not self.value_checkpoint_id:
                raise ValueError(
                    "Formal Critic phase requires both StateEncoder and ValueNetwork checkpoints"
                )
        self._apply_execution_mode()

    def _get_current_episode(self) -> Optional[Any]:
        if self.env_interface is None:
            return None
        try:
            return PartnrRuntime(self.env_interface).current_episode
        except Exception:
            return None

    def _get_task_family(self, info: Optional[Dict[str, Any]] = None) -> str:
        if isinstance(info, dict) and info.get("task_family"):
            return str(info["task_family"])
        episode = self._get_current_episode()
        if episode is None:
            return "other"
        return infer_task_family(episode)

    def _copy_encode_artifacts(self) -> Dict[str, Any]:
        return self.state_encoder.get_last_forward_record()

    def evaluate(self, state: Any, action: Any = None) -> float:
        """
        Evaluate state value V(s).

        Args:
            state: world_state_dict or pre-encoded state vector
            action: Action (not used in V(s), kept for interface compatibility)

        Returns:
            value: V(s) estimate
        """
        # Encode state if needed
        if isinstance(state, dict):
            state_vec = self.state_encoder.encode(state)
        else:
            state_vec = state

        # Ensure tensor is on correct device
        if not isinstance(state_vec, torch.Tensor):
            state_vec = torch.tensor(state_vec, dtype=torch.float32, device=self.device)
        else:
            state_vec = state_vec.to(self.device)

        # Forward pass through value network
        with torch.no_grad():
            value = self.value_network(state_vec).item()

        return value

    def update(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
        info: Dict[str, Any]
    ) -> None:
        """
        Update Critic based on transition.

        Args:
            state: Current world_state_dict
            action: Action taken
            reward: Environment reward
            next_state: Next world_state_dict
            done: Episode termination flag
            info: Additional info. ``task_instruction`` remains the
                planner-visible compatibility field; ``reward_instruction``
                carries the canonical goal for reward shaping.
        """
        # Apply LLM reward shaping if enabled
        if self.reward_shaper:
            reward_instruction = info.get(
                "reward_instruction",
                info.get("canonical_instruction", info.get("task_instruction", "")),
            )

            from habitat_llm.evaluation.runtime.planning_clock import (reward_shaping_context)

            enhanced_info = reward_shaping_context(
                info, getattr(self.env_interface, "planner", None)
            )
            enhanced_info['planning_step_count'] = critic_records._info_planning_step_count(info)
            enhanced_info['sim_step_count'] = critic_records._info_sim_step_count(info)

            shaped_reward = self.reward_shaper.shape_reward(
                state,
                action,
                next_state,
                reward,
                reward_instruction,
                enhanced_info,
            )
            self.reward_shaper_valid = bool(
                self.reward_shaper_valid
                and getattr(self.reward_shaper, "valid", True)
            )
            if not self.reward_shaper_valid:
                self.critic_lifecycle_valid = False
        else:
            shaped_reward = reward

        # Encode states
        task_family = self._get_task_family(info)
        state_info = critic_records._build_encode_info(info, "state", task_family)
        next_state_info = critic_records._build_encode_info(info, "next_state", task_family)
        state_vec = self.state_encoder.encode(state, state_info)
        state_artifacts = self._copy_encode_artifacts()
        next_state_vec = self.state_encoder.encode(next_state, next_state_info)
        next_state_artifacts = self._copy_encode_artifacts()

        self.recorder.record(
            state_vec=state_vec.detach().cpu(), next_state_vec=next_state_vec.detach().cpu(),
            action=action, reward_env=reward, reward_shaped=shaped_reward,
            done=done, info=info, state=state, next_state=next_state,
            state_artifacts=state_artifacts, next_state_artifacts=next_state_artifacts,
            task_family=task_family,
        )

        # Process episode when done
        if done:
            self._process_episode()

    def reset(self) -> None:
        """Begin a new recording while preserving the fixed evaluator."""
        self.recorder.reset()
        self.last_episode_result = None
        self.last_episode_value_history = []
        self.last_episode_value_delta_history = []
        self.last_episode_value_variance = 0.0
        self.last_episode_value_delta_variance = 0.0
        self.last_episode_stability_trace_summary = {}

    def force_end_episode(self) -> None:
        if self.recorder.transitions:
            self.recorder.transitions[-1]["done"] = True
            self._process_episode()

    def _process_episode(self) -> None:
        """
        Process complete episode:
        1. Compute V(s) and V(s') for all transitions
        2. Calculate GAE advantages
        3. Update value network
        4. Run LLM offline analysis (if enabled)
        """
        if not self.recorder.transitions:
            return
        recording = self.recorder.finish()
        transitions = recording.transitions

        # Unpack buffer
        states = torch.stack([transition["state_vec"] for transition in transitions]).to(
            self.device
        )
        next_states = torch.stack(
            [transition["next_state_vec"] for transition in transitions]
        ).to(self.device)
        rewards = np.array(
            [transition["reward_shaped"] for transition in transitions],
            dtype=np.float32,
        )
        dones = np.array(
            [transition["done"] for transition in transitions],
            dtype=np.float32,
        )
        infos = [transition["info"] for transition in transitions]

        # Compute V(s) and V(s')
        with torch.no_grad():
            values_tensor, state_value_features_tensor = self.value_network.forward_with_features(states)
            next_values_tensor, next_value_features_tensor = self.value_network.forward_with_features(next_states)
            values = values_tensor.cpu().numpy()
            next_values = next_values_tensor.cpu().numpy()
            state_value_features = state_value_features_tensor.cpu().numpy()
            next_value_features = next_value_features_tensor.cpu().numpy()

        value_array = np.asarray(values, dtype=np.float32).reshape(-1)
        value_delta_array = np.diff(value_array)
        self.last_episode_value_history = [float(v) for v in value_array.tolist()]
        self.last_episode_value_delta_history = [
            float(v) for v in value_delta_array.tolist()
        ]
        self.last_episode_value_variance = (
            float(np.var(value_array)) if value_array.size > 1 else 0.0
        )
        self.last_episode_value_delta_variance = (
            float(np.var(value_delta_array)) if value_delta_array.size > 0 else 0.0
        )
        self.training_stats["last_episode_value_variance"] = (
            self.last_episode_value_variance
        )
        self.training_stats["last_episode_value_delta_variance"] = (
            self.last_episode_value_delta_variance
        )

        # Compute GAE
        advantages, returns = compute_gae(
            rewards, values, next_values, dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )
        td_errors = rewards + self.gamma * next_values * (1.0 - dones) - values
        self.last_episode_stability_trace_summary = (
            self._compute_stability_trace_summary(
                values=values,
                next_values=next_values,
                rewards=rewards,
                dones=dones,
                advantages=advantages,
                returns=returns,
                value_features=state_value_features,
            )
        )
        self.training_stats.update(
            {
                f"last_episode_{key}": value
                for key, value in self.last_episode_stability_trace_summary.items()
                if isinstance(value, (int, float, str, bool))
            }
        )
        # Update value network
        if self.update_value_network:
            self._update_value_network(states, returns)
        result = CriticEpisodeResult(
            recording=recording, values=values, next_values=next_values,
            value_features=state_value_features, next_value_features=next_value_features,
            advantages=advantages, returns=returns, td_errors=td_errors,
            metadata={
                "inference_mode": self.inference_mode,
                "state_encoder_input_variant": self.state_encoder.input_variant,
                "state_encoder_context_variant": self.state_encoder.context_variant,
                "gamma": self.gamma, "gae_lambda": self.gae_lambda,
                "critic_phase": self.phase, "judge_model": self.judge_model,
                "state_encoder_id": self.state_encoder_id,
                "value_checkpoint_id": self.value_checkpoint_id,
                "reward_shaper_valid": bool(self.reward_shaper_valid),
                "critic_lifecycle_valid": bool(self.critic_lifecycle_valid),
            },
        )
        self.last_episode_result = result

        if self.offline_analyzer:
            result.offline_analysis = self._analyze_episode(result)

        if hasattr(self.state_encoder, "flush_debug"):
            try:
                self.state_encoder.flush_debug(infos[-1] if infos else None)
            except Exception as e:
                logger.debug(f"StateEncoder debug flush failed: {e}")

        # Save checkpoint if enabled
        self.training_stats["episodes_trained"] += 1
        if (self.save_checkpoints and
            self.training_stats["episodes_trained"] % self.checkpoint_frequency == 0):
            self.save_checkpoint()

    def _analyze_episode(self, result: CriticEpisodeResult) -> dict:
        transitions = result.recording.transitions
        infos = [transition["info"] for transition in transitions]
        selected_indices, tags_by_index, _ = self.recorder.selection.select(
            transitions, result.td_errors,
        )
        trajectory = build_offline_trajectory(
            self.state_encoder._generate_state_description,
            transitions, selected_indices, tags_by_index, result.recording.focus_records,
        )
        return self.offline_analyzer.analyze_episode(
            trajectory=trajectory,
            task_instruction=infos[0].get("policy_instruction", infos[0].get("task_instruction", "")),
            success=infos[-1].get("task_state_success", False),
            percent_complete=infos[-1].get("task_percent_complete", 0.0),
            total_reward=sum(t["reward_shaped"] for t in transitions),
            episode_id=infos[0].get("episode_id"),
            episode_filename=infos[0].get("episode_filename"),
            planning_step_count=max(critic_records._info_planning_step_count(info) for info in infos),
        )

    def _compute_stability_trace_summary(
        self,
        *,
        values: np.ndarray,
        next_values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        value_features: np.ndarray,
    ) -> Dict[str, Any]:
        """Summarize the critic trajectory for beta-stability.

        The paper definition uses an execution oscillation loss over value
        variation, TD residual spikes, and GAE advantages. At runtime we expose
        the raw diagonal proxy, while the perturbation-level beta is computed
        later against clean references.
        """
        value_arr = np.asarray(values, dtype=np.float32).reshape(-1)
        next_value_arr = np.asarray(next_values, dtype=np.float32).reshape(-1)
        reward_arr = np.asarray(rewards, dtype=np.float32).reshape(-1)
        done_arr = np.asarray(dones, dtype=np.float32).reshape(-1)
        advantage_arr = np.asarray(advantages, dtype=np.float32).reshape(-1)
        return_arr = np.asarray(returns, dtype=np.float32).reshape(-1)
        if value_arr.size == 0:
            return {
                "critic_trace_len": 0,
                "oscillation_loss": 0.0,
                "oscillation_loss_valid": False,
                "oscillation_source": "empty_critic_trace",
                "td_error_mean_abs": 0.0,
                "td_error_p95_abs": 0.0,
                "gae_mean_abs": 0.0,
                "gae_p95_abs": 0.0,
                "return_target_variance": 0.0,
            }

        td_errors = reward_arr + self.gamma * next_value_arr * (1.0 - done_arr) - value_arr
        value_deltas = np.diff(value_arr, prepend=value_arr[0])
        if value_features is not None and np.asarray(value_features).ndim == 2:
            feature_arr = np.asarray(value_features, dtype=np.float32)
            feature_deltas = np.linalg.norm(
                np.diff(feature_arr, axis=0, prepend=feature_arr[:1]),
                axis=1,
            )
        else:
            feature_deltas = np.zeros_like(value_arr)

        components = np.stack(
            [
                np.abs(value_deltas),
                np.abs(td_errors),
                np.abs(advantage_arr),
                np.abs(feature_deltas),
            ],
            axis=1,
        )
        weights = np.asarray(
            self.config.get(
                "stability_oscillation_component_weights",
                [1.0, 1.0, 1.0, 0.25],
            ),
            dtype=np.float32,
        )
        if weights.size != components.shape[1]:
            weights = np.asarray([1.0, 1.0, 1.0, 0.25], dtype=np.float32)
        step_loss = np.sqrt(np.sum((components * weights) ** 2, axis=1))
        oscillation_loss = float(np.mean(step_loss)) if step_loss.size else 0.0
        abs_td = np.abs(td_errors)
        abs_adv = np.abs(advantage_arr)
        return {
            "critic_trace_len": int(value_arr.size),
            "oscillation_loss": oscillation_loss,
            "oscillation_loss_valid": True,
            "oscillation_source": "critic_value_td_gae",
            "td_error_mean_abs": float(np.mean(abs_td)) if abs_td.size else 0.0,
            "td_error_p95_abs": float(np.percentile(abs_td, 95)) if abs_td.size else 0.0,
            "gae_mean_abs": float(np.mean(abs_adv)) if abs_adv.size else 0.0,
            "gae_p95_abs": float(np.percentile(abs_adv, 95)) if abs_adv.size else 0.0,
            "return_target_variance": (
                float(np.var(return_arr)) if return_arr.size > 1 else 0.0
            ),
        }

    def _update_value_network(self, states: torch.Tensor, returns: np.ndarray) -> None:
        """
        Update value network using computed returns.

        Loss: MSE(V(s), returns)

        Args:
            states: Batch of state vectors [T, state_dim]
            returns: Target returns [T]
        """
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.device)

        # Forward pass
        predicted_values = self.value_network(states)

        # Compute loss
        value_loss = F.mse_loss(predicted_values, returns_tensor)

        # Backward pass
        self.value_optimizer.zero_grad()
        value_loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), max_norm=1.0)

        # Update weights
        self.value_optimizer.step()

        # Update statistics
        self.training_stats["value_loss"] = value_loss.item()
        self.training_stats["mean_predicted_value"] = predicted_values.mean().item()
        self.training_stats["mean_return"] = returns.mean()

        logger.debug(f"Value network updated: loss={value_loss.item():.4f}, "
                    f"mean_pred={predicted_values.mean().item():.4f}, "
                    f"mean_return={returns.mean():.4f}")

    def compute_q_value(self, state: Any, action: Any, reward: float,
                       next_state: Any, done: bool) -> float:
        """
        Compute Q(s,a) = r + γ V(s') (1 - done)

        This is an approximate Q-value since we only have V network.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode termination flag

        Returns:
            q_value: Q(s,a) estimate
        """
        next_value = self.evaluate(next_state)
        q_value = reward + self.gamma * next_value * (1 - done)
        return q_value

    def compute_bellman_error(self, state: Any, action: Any, reward: float,
                              next_state: Any, done: bool) -> float:
        """
        Compute TD error (Bellman Error):
        δ = r + γ V(s') (1 - done) - V(s)

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode termination flag

        Returns:
            td_error: Temporal difference error
        """
        current_value = self.evaluate(state)
        next_value = self.evaluate(next_state)

        td_error = reward + self.gamma * next_value * (1 - done) - current_value
        return td_error

    def get_advantage(self, state: Any, action: Any, reward: float,
                     next_state: Any, done: bool) -> float:
        """
        Compute 1-step advantage estimate:
        A(s,a) = Q(s,a) - V(s) = δ

        Note: In _process_episode we use GAE for more accurate advantage.
        This method provides a quick 1-step estimate.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Episode termination flag

        Returns:
            advantage: 1-step advantage estimate
        """
        return self.compute_bellman_error(state, action, reward, next_state, done)

    def _get_recent_value_history(self, window: int = 10) -> List[float]:
        if len(self.recorder.transitions) >= 1:
            states = [transition["state_vec"] for transition in self.recorder.transitions]
            states_tensor = torch.stack(states).to(self.device)
            with torch.no_grad():
                values = self.value_network(states_tensor).cpu().numpy().flatten()
            history = [float(value) for value in values.tolist()]
        else:
            history = list(self.last_episode_value_history)

        if window > 0 and len(history) > window:
            history = history[-window:]
        return history

    def get_recent_value_statistics(self, window: int = 10) -> Dict[str, Any]:
        value_history = self._get_recent_value_history(window=window)
        if len(value_history) > 1:
            value_variance = float(np.var(value_history))
            value_deltas = np.diff(np.asarray(value_history, dtype=np.float32))
            value_delta_variance = (
                float(np.var(value_deltas)) if value_deltas.size > 0 else 0.0
            )
            delta_history = [float(value) for value in value_deltas.tolist()]
        else:
            value_variance = 0.0
            value_delta_variance = 0.0
            delta_history = []

        return {
            "value_history": value_history,
            "value_delta_history": delta_history,
            "value_variance": value_variance,
            "value_delta_variance": value_delta_variance,
        }

    def get_stability_trace_summary(self) -> Dict[str, Any]:
        """Return the last completed episode's critic-derived stability summary."""
        return dict(self.last_episode_stability_trace_summary or {})

    def compute_value_variance(self, window: int = 10) -> float:
        """
        Compute the variance of Value function V(s) over a sliding window.
        Metrics.tex: sigma^2_V
        """
        return float(
            self.get_recent_value_statistics(window=window)["value_variance"]
        )

    def compute_value_delta_variance(self, window: int = 10) -> float:
        """
        Compute the variance of first-order value deltas.
        """
        return float(
            self.get_recent_value_statistics(window=window)["value_delta_variance"]
        )

    def save_checkpoint(self, path: Optional[str] = None) -> None:
        """
        Save model checkpoint.

        Args:
            path: Optional custom path. If None, uses default checkpoint dir.
        """
        if path is None:
            episode_num = self.training_stats["episodes_trained"]
            filename = f"critic_checkpoint_ep{episode_num}.pt"
            path = f"{self.checkpoint_dir}/{filename}"

        try:
            torch.save({
                'state_encoder': self.state_encoder.state_dict(),
                'value_network': self.value_network.state_dict(),
                'optimizer': self.value_optimizer.state_dict(),
                'training_stats': self.training_stats,
                'config': self.config,
            }, path)
            logger.info(f"Saved checkpoint to {path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def load_checkpoint(self, path: str) -> None:
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.state_encoder.load_state_dict(checkpoint['state_encoder'])
            self.value_network.load_state_dict(checkpoint['value_network'])
            self.value_optimizer.load_state_dict(checkpoint['optimizer'])
            self.training_stats = checkpoint.get('training_stats', self.training_stats)
            self._apply_execution_mode()
            logger.info(f"Loaded checkpoint from {path}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """Return numerical results independently of artifact publication."""
        return self.training_stats.copy()
