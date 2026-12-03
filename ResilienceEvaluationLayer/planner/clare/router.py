"""Autonomous minimum-reconstruction-error routing over frozen text features."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .adapter_manager import AdapterManager
from .reconstruction import ReconstructionModel, feature_matrix


@dataclass(frozen=True)
class RouterResult:
    matched_task_id: str | None
    confidence: float
    is_ood: bool
    embedding: np.ndarray
    discriminator_id: str | None = None
    reconstruction_error: float | None = None
    novelty_score: float | None = None


class TaskRouter:
    def __init__(
        self, adapter_manager: AdapterManager, *,
        embedding_model: str = "all-MiniLM-L6-v2", expansion_threshold: float = 1.0,
        latent_dim: int = 8, min_samples: int = 3, error_std_floor: float = 1e-4,
        encoder: Any = None,
    ) -> None:
        if (
            not math.isfinite(expansion_threshold) or not math.isfinite(error_std_floor)
            or expansion_threshold <= 0 or min_samples < 2 or latent_dim < 0 or error_std_floor <= 0
        ):
            raise ValueError("CLARE routing requires positive thresholds and at least two samples")
        self.adapter_manager = adapter_manager
        self.embedding_model = embedding_model
        self.expansion_threshold = float(expansion_threshold)
        self.latent_dim = int(latent_dim)
        self.min_samples = int(min_samples)
        self.error_std_floor = float(error_std_floor)
        self._encoder = encoder
        self._routing_count = 0
        self._ood_count = 0
        for model in adapter_manager.discriminators.values():
            if model.embedding_model != embedding_model:
                raise ValueError("CLARE embedding_model must match the persisted discriminators")

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embedding_model)
        return self._encoder

    def embed(self, instructions: list[str], observations: list[str] | None = None) -> np.ndarray:
        if not instructions or any(not str(text).strip() for text in instructions):
            raise ValueError("CLARE routing requires nonempty task instructions")
        values = self.encoder.encode(instructions, convert_to_numpy=True, normalize_embeddings=True)
        features = feature_matrix(values)
        if features.shape[0] != len(instructions):
            raise ValueError("CLARE encoder must return one feature vector per instruction")
        observations = list(observations) if observations is not None else [""] * len(instructions)
        if len(observations) != len(instructions):
            raise ValueError("CLARE requires one observation per instruction")
        state_features = np.zeros_like(features)
        observed_indices = [index for index, text in enumerate(observations) if text.strip()]
        if observed_indices:
            state_values = feature_matrix(self.encoder.encode(
                [observations[index] for index in observed_indices],
                convert_to_numpy=True, normalize_embeddings=True,
            ))
            if state_values.shape != (len(observed_indices), features.shape[1]):
                raise ValueError("CLARE observation features must share the instruction encoder dimension")
            state_features[observed_indices] = state_values
        return np.concatenate([features, state_features], axis=1) / np.sqrt(2.0)

    def score(self, features) -> dict[str, tuple[float, float]]:
        return {
            task_id: (float(model.errors(features).mean()), model.novelty(features))
            for task_id, model in self.adapter_manager.discriminators.items()
        }

    def route(self, instruction: str, observation_text: str = "") -> RouterResult:
        features = self.embed([instruction], [observation_text])
        scores = self.score(features)
        is_ood = all(novelty > self.expansion_threshold for _, novelty in scores.values())
        self._routing_count += 1
        self._ood_count += int(is_ood)
        if not scores:
            return RouterResult(None, 0.0, True, features[0])
        selected = min(scores, key=lambda key: (scores[key][0], key))
        error, novelty = scores[selected]
        model = self.adapter_manager.discriminators[selected]
        # This support score is descriptive; routing accuracy requires task labels.
        return RouterResult(
            model.adapter_id, 1.0 / (1.0 + novelty), is_ood, features[0],
            selected, error, novelty,
        )

    def fit_discriminator(self, task_id: str, adapter_id: str, features) -> ReconstructionModel:
        return ReconstructionModel.fit(
            features, task_id=task_id, adapter_id=adapter_id,
            embedding_model=self.embedding_model, latent_dim=self.latent_dim,
            min_samples=self.min_samples, error_std_floor=self.error_std_floor,
        )

    def get_routing_stats(self) -> dict[str, float | int]:
        return {
            "clare_total_routings": self._routing_count,
            "clare_ood_rate": self._ood_count / self._routing_count if self._routing_count else 0.0,
            "clare_discriminator_count": len(self.adapter_manager.discriminators),
        }
