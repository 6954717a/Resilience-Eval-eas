"""Deterministic Critic component checkpoints and parent-side value training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from habitat_llm.evaluation.recording.reader import (load_full_stability_export)


CRITIC_COMPONENT_SCHEMA_VERSION = 1


def preflight_reward_shaper(critic_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Issue one real structured Judge request before formal collection."""

    config = dict(critic_config)
    if not bool(config.get("use_llm_shaping", False)):
        return {"valid": True, "reason": "llm_shaping_disabled"}
    try:
        from openai import OpenAI
        import os

        from habitat_llm.evaluation.critic.judges import (LLMRewardShaper)

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return {"valid": False, "reason": "OPENAI_API_KEY_missing"}
        client = OpenAI(
            base_url=str(config.get("llm_base_url") or "") or None,
            api_key=api_key,
        )
        shaper = LLMRewardShaper(client, config)
        valid, reason, result = shaper.preflight()
        return {"valid": bool(valid), "reason": str(reason), "result": result}
    except Exception as exc:
        return {
            "valid": False,
            "reason": f"reward_shaper_preflight_failed:{type(exc).__name__}",
        }


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_dict_digest(state_dict: Mapping[str, Any], identity: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    )
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _load_payload(path: Path) -> Dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Critic checkpoint payload is not a mapping: {path}")
    return dict(payload)


def _save_payload(payload: Mapping[str, Any], path: Path) -> None:
    """Publish complete component files atomically for concurrent readers."""
    import os
    import tempfile
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def checkpoint_component_id(path: Optional[str], component: str) -> str:
    if not path:
        return ""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        return ""
    payload = _load_payload(checkpoint_path)
    metadata = payload.get("metadata") or {}
    metadata_key = (
        "value_checkpoint_id" if component == "value_network" else f"{component}_id"
    )
    recorded = str(metadata.get(metadata_key) or "")
    state_dict = payload.get(component)
    if not isinstance(state_dict, Mapping):
        return ""
    identity = metadata.get("identity") or {"component": component}
    actual = _state_dict_digest(state_dict, identity)
    if recorded and recorded != actual:
        raise ValueError(f"Critic checkpoint integrity mismatch: {checkpoint_path}")
    return actual


def value_target_signature(config: Mapping[str, Any]) -> str:
    keys = ("gamma", "gae_lambda", "shaping_weight", "use_llm_shaping", "llm_model", "llm_base_url",
            "reward_shaper_json_mode", "call_on_planning_steps", "llm_call_frequency",
            "planning_step_window", "evaluate_on_rebound")
    return _canonical_digest({key: config.get(key) for key in keys})


def value_training_export_status(export: Any, *, state_encoder_id: str, judge_model: str, expected_dim: int) -> str:
    """Accept complete training trajectories with finite, consistently encoded targets."""
    if not export.valid:
        return export.missing_reason
    metadata = export.metadata
    if metadata.get("critic_phase") != "training_collect":
        return "training_phase_mismatch"
    if metadata.get("state_encoder_id") != state_encoder_id:
        return "training_encoder_mismatch"
    if str(metadata.get("judge_model", "")).casefold() != str(judge_model).casefold():
        return "training_judge_mismatch"
    if not metadata.get("reward_shaper_valid", False):
        return "training_reward_shaper_invalid"
    if not export.records:
        return "training_records_missing"
    for record in export.records:
        try:
            vector = np.asarray(record.get("state_vector"), dtype=np.float32)
            target = float(record.get("return_target"))
        except (TypeError, ValueError):
            return "training_target_missing"
        if vector.shape != (expected_dim,) or not np.all(np.isfinite(vector)) or not np.isfinite(target):
            return "training_vector_or_target_invalid"
    return ""


def validate_value_metadata(metadata: Mapping[str, Any], *, state_encoder_id: str, judge_model: str) -> str:
    """Return an explicit reason when a value head has incompatible training provenance."""
    identity = metadata.get("identity") or {}
    if metadata.get("trained") is not True:
        return "value_checkpoint_training_required"
    if not state_encoder_id or identity.get("state_encoder_id") != state_encoder_id:
        return "value_checkpoint_encoder_mismatch"
    if str(identity.get("judge_model") or "").strip().casefold() != str(judge_model).strip().casefold():
        return "value_checkpoint_judge_mismatch"
    if int(identity.get("training_samples", 0)) <= 0:
        return "value_checkpoint_training_samples_missing"
    return ""


def value_checkpoint_status(path: str, *, state_encoder_id: str, judge_model: str, target_signature: str = "") -> Dict[str, Any]:
    if not path or not Path(path).is_file():
        return {"valid": False, "reason": "value_checkpoint_missing", "value_checkpoint_id": ""}
    payload = _load_payload(Path(path))
    reason = validate_value_metadata(payload.get("metadata") or {}, state_encoder_id=state_encoder_id, judge_model=judge_model)
    if target_signature and (payload.get("metadata", {}).get("identity", {}).get("target_signature") != target_signature):
        reason = "value_checkpoint_target_mismatch"
    component_id = checkpoint_component_id(path, "value_network")
    return {"valid": bool(component_id and not reason), "reason": reason or ("" if component_id else "value_weights_missing"),
            "value_checkpoint_id": component_id}


def ensure_bootstrap_critic_components(
    critic_config: Mapping[str, Any],
    *,
    model_root: Path,
    judge_model: str,
) -> Dict[str, str]:
    """Create deterministic shared-encoder and Judge bootstrap-value weights."""

    import torch

    from habitat_llm.evaluation.critic.a2c import (A2CCritic)
    from habitat_llm.evaluation.critic.networks.state_encoder import (STATE_ENCODER_FEATURE_SCHEMA_VERSION)

    config = dict(critic_config)
    initialization_seed = int(config.get("initialization_seed", 47668090))
    state_identity = {
        "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
        "initialization_seed": initialization_seed,
        "state_encoder": config.get("state_encoder", {}),
        "feature_schema_version": STATE_ENCODER_FEATURE_SCHEMA_VERSION,
    }
    value_identity = {
        "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
        "initialization_seed": initialization_seed,
        "judge_model": str(judge_model),
        "state_dim": (config.get("state_encoder", {}) or {}).get("dims", {}).get(
            "output", 128
        ),
        "value_hidden_dims": config.get("value_hidden_dims", [256, 128, 64]),
        "dropout_rate": config.get("dropout_rate", 0.1),
    }
    state_key = _canonical_digest(state_identity)[:20]
    value_key = _canonical_digest(value_identity)[:20]
    state_path = Path(model_root) / "state_encoder" / state_key / "state_encoder.pt"
    value_path = (
        Path(model_root)
        / "value_network"
        / str(judge_model).replace("/", "-")
        / value_key
        / "bootstrap_value.pt"
    )

    if not state_path.exists() or not value_path.exists():
        bootstrap_config = dict(config)
        bootstrap_config.update(
            {
                "use_llm_shaping": False,
                "use_llm_offline": False,
                "save_checkpoints": False,
                "device": "cpu",
                "update_value_network": False,
                "freeze_state_encoder": True,
                "state_encoder_checkpoint": "",
                "value_checkpoint": "",
            }
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization_seed)
            critic = A2CCritic(bootstrap_config, env_interface=None)
        if not state_path.exists():
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_dict = critic.state_encoder.state_dict()
            state_encoder_id = _state_dict_digest(state_dict, state_identity)
            _save_payload(
                {
                    "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
                    "state_encoder": state_dict,
                    "metadata": {
                        "state_encoder_id": state_encoder_id,
                        "identity": state_identity,
                    },
                },
                state_path,
            )
        if not value_path.exists():
            value_path.parent.mkdir(parents=True, exist_ok=True)
            value_dict = critic.value_network.state_dict()
            value_checkpoint_id = _state_dict_digest(value_dict, value_identity)
            _save_payload(
                {
                    "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
                    "value_network": value_dict,
                    "metadata": {
                        "value_checkpoint_id": value_checkpoint_id,
                        "identity": value_identity,
                        "trained": False,
                    },
                },
                value_path,
            )

    return {
        "state_encoder_checkpoint": str(state_path),
        "state_encoder_id": checkpoint_component_id(
            str(state_path), "state_encoder"
        ),
        "bootstrap_value_checkpoint": str(value_path),
        "bootstrap_value_checkpoint_id": checkpoint_component_id(
            str(value_path), "value_network"
        ),
    }


def train_value_checkpoint_from_exports(
    critic_config: Mapping[str, Any],
    export_paths: Sequence[Path],
    *,
    bootstrap_checkpoint: Path,
    output_path: Path,
    judge_model: str,
    state_encoder_id: str,
) -> Dict[str, Any]:
    """Fit one Judge value head from isolated-worker transition exports."""

    import torch

    from habitat_llm.evaluation.critic.networks import (ValueNetwork)

    states = []
    targets = []
    used_exports = []
    sample_sources = []
    excluded = []
    expected_dim = int((critic_config.get("state_encoder", {}) or {}).get("dims", {}).get("output", 128))
    for raw_path in sorted(export_paths, key=str):
        path = Path(raw_path)
        export = load_full_stability_export(path)
        reason = value_training_export_status(export, state_encoder_id=state_encoder_id,
                                              judge_model=judge_model, expected_dim=expected_dim)
        if reason:
            excluded.append({"path": str(path), "reason": reason})
            continue
        for record in export.records:
            states.append(np.asarray(record["state_vector"], dtype=np.float32))
            targets.append(float(record["return_target"]))
            sample_sources.append(str(path))
        used_exports.append(str(path))
    if not states:
        return {
            "valid": False,
            "reason": "no_value_training_transitions",
            "used_exports": used_exports,
            "excluded": excluded,
        }

    config = dict(critic_config)
    lifecycle = dict(config.get("lifecycle", {}) or {})
    device = str(config.get("device", "cpu"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    seed = int(config.get("initialization_seed", 47668090))
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    state_dim = int(states[0].shape[0])
    model = ValueNetwork(
        state_dim=state_dim,
        hidden_dims=config.get("value_hidden_dims", [256, 128, 64]),
        dropout_rate=float(config.get("dropout_rate", 0.1)),
        device=device,
    )
    bootstrap_payload = _load_payload(Path(bootstrap_checkpoint))
    model.load_state_dict(bootstrap_payload["value_network"])
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config.get("value_lr", 1.0e-3))
    )
    loss_fn = torch.nn.MSELoss()
    x = torch.as_tensor(np.stack(states), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.float32, device=device)
    epochs = int(lifecycle.get("value_training_epochs", 20))
    batch_size = max(1, int(lifecycle.get("value_training_batch_size", 256)))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    # Split whole trajectories so adjacent transitions remain in the same partition.
    validation_sources = set(used_exports[-max(1, len(used_exports) // 5):]) if len(used_exports) > 1 else set()
    training_indices = torch.tensor([i for i, source in enumerate(sample_sources) if source not in validation_sources], device=device)
    validation_indices = torch.tensor([i for i, source in enumerate(sample_sources) if source in validation_sources], dtype=torch.long, device=device)
    final_loss = float("nan")
    for _ in range(max(1, epochs)):
        order = training_indices[torch.randperm(len(training_indices), generator=generator).to(device)]
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size].to(device)
            predicted = model(x[indices])
            loss = loss_fn(predicted, y[indices])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            final_loss = float(loss.detach().cpu().item())
    model.eval()
    with torch.no_grad():
        train_mse = float(loss_fn(model(x[training_indices]), y[training_indices]).cpu().item())
        validation_mse = (float(loss_fn(model(x[validation_indices]), y[validation_indices]).cpu().item())
                          if len(validation_indices) else None)
    if not np.isfinite(train_mse) or (validation_mse is not None and not np.isfinite(validation_mse)):
        return {"valid": False, "reason": "value_training_nonfinite_loss", "excluded": excluded}
    identity = {
        "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
        "judge_model": str(judge_model),
        "state_encoder_id": str(state_encoder_id),
        "source_hashes": sorted(_file_digest(Path(path)) for path in used_exports),
        "training_samples": len(training_indices),
        "validation_samples": len(validation_indices),
        "validation_source_hashes": sorted(_file_digest(Path(path)) for path in validation_sources),
        "target_signature": value_target_signature(config),
        "epochs": max(1, epochs),
        "value_hidden_dims": config.get("value_hidden_dims", [256, 128, 64]),
    }
    state_dict = model.state_dict()
    value_checkpoint_id = _state_dict_digest(state_dict, identity)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_payload(
        {
            "schema_version": CRITIC_COMPONENT_SCHEMA_VERSION,
            "value_network": state_dict,
            "metadata": {
                "value_checkpoint_id": value_checkpoint_id,
                "identity": identity,
                "trained": True,
                "final_loss": final_loss,
                "training_mse": train_mse,
                "validation_mse": validation_mse,
            },
        },
        output_path,
    )
    return {
        "valid": True,
        "value_checkpoint": str(output_path),
        "value_checkpoint_id": value_checkpoint_id,
        "training_samples": len(training_indices),
        "total_samples": len(states),
        "used_exports": used_exports,
        "excluded": excluded,
        "final_loss": final_loss,
        "training_mse": train_mse,
        "validation_mse": validation_mse,
        "validation_samples": len(validation_indices),
    }


__all__ = [
    "CRITIC_COMPONENT_SCHEMA_VERSION",
    "checkpoint_component_id",
    "ensure_bootstrap_critic_components",
    "preflight_reward_shaper",
    "train_value_checkpoint_from_exports",
]
