"""Autoencoder reconstruction model for CLARE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FEATURE_SCHEMA = "instruction_and_initial_world_text_v1"


def feature_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("CLARE features must be a finite, nonempty matrix")
    return matrix


@dataclass(frozen=True)
class ReconstructionModel:
    task_id: str
    adapter_id: str
    embedding_model: str
    center: np.ndarray
    basis: np.ndarray
    error_mean: float
    error_std: float
    sample_count: int

    @classmethod
    def fit(
        cls, features, *, task_id: str, adapter_id: str, embedding_model: str,
        latent_dim: int, min_samples: int, error_std_floor: float,
    ) -> "ReconstructionModel":
        matrix = feature_matrix(features)
        if matrix.shape[0] < min_samples or min_samples < 2:
            raise ValueError("CLARE reconstruction fitting requires its declared minimum samples")
        if latent_dim < 0 or not np.isfinite(error_std_floor) or error_std_floor <= 0:
            raise ValueError("CLARE latent_dim must be nonnegative and error_std_floor positive")
        center = matrix.mean(axis=0)
        centered = matrix - center
        _, singular_values, vectors = np.linalg.svd(centered, full_matrices=False)
        # Preserve a residual direction for detecting distribution changes.
        rank = min(
            latent_dim, matrix.shape[0] - 2, matrix.shape[1] - 1,
            int(np.count_nonzero(singular_values > 1e-10)),
        )
        basis = vectors[:rank].copy()
        residual = centered - (centered @ basis.T) @ basis
        errors = np.mean(residual**2, axis=1)
        center.setflags(write=False)
        basis.setflags(write=False)
        return cls(
            task_id, adapter_id, embedding_model, center, basis,
            float(errors.mean()), max(float(errors.std()), error_std_floor),
            int(matrix.shape[0]),
        )

    def errors(self, features) -> np.ndarray:
        matrix = feature_matrix(features)
        if matrix.shape[1] != self.center.size:
            raise ValueError("CLARE feature dimension must match its frozen discriminator")
        centered = matrix - self.center
        residual = centered - (centered @ self.basis.T) @ self.basis
        return np.mean(residual**2, axis=1)

    def novelty(self, features) -> float:
        """Return mean absolute standardized reconstruction loss."""
        return float(np.abs((self.errors(features) - self.error_mean) / self.error_std).mean())

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "adapter_id": self.adapter_id,
            "embedding_model": self.embedding_model,
            "center": self.center.tolist(), "basis": self.basis.tolist(),
            "error_mean": self.error_mean, "error_std": self.error_std,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReconstructionModel":
        center = np.asarray(data["center"], dtype=np.float64)
        basis = np.asarray(data["basis"], dtype=np.float64)
        if basis.size == 0:
            basis = np.empty((0, center.size), dtype=np.float64)
        if (
            center.ndim != 1 or center.size < 1 or basis.ndim != 2
            or basis.shape[1] != center.size or not np.isfinite(center).all()
            or not np.isfinite(basis).all()
        ):
            raise ValueError("CLARE persisted reconstruction parameters require finite aligned shapes")
        if basis.shape[0] >= center.size or not np.allclose(
            basis @ basis.T, np.eye(basis.shape[0]), atol=1e-8
        ):
            raise ValueError("CLARE persisted reconstruction basis must be orthonormal with a residual subspace")
        mean, std = float(data["error_mean"]), float(data["error_std"])
        count = int(data["sample_count"])
        if not np.isfinite([mean, std]).all() or mean < 0 or std <= 0 or count < 2:
            raise ValueError("CLARE persisted calibration requires finite statistics and sample support")
        center.setflags(write=False)
        basis.setflags(write=False)
        return cls(
            str(data["task_id"]), str(data["adapter_id"]), str(data["embedding_model"]),
            center, basis, mean, std, count,
        )
