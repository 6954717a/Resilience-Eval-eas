"""Normalize StateEncoder settings at the network construction boundary."""
import os
from typing import Any, Dict, Mapping, Optional

def _nested_get(
    payload: Mapping[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def normalize_state_encoder_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    state_encoder_cfg = config.get("state_encoder", {}) or {}

    def _get(default: Any, *nested_keys: str, flat_key: Optional[str] = None) -> Any:
        nested_value = _nested_get(state_encoder_cfg, *nested_keys, default=None)
        if nested_value is not None:
            return nested_value
        if flat_key is not None and flat_key in config:
            return config.get(flat_key)
        return default

    normalized = {
        "text_dim": int(_get(384, "dims", "text", flat_key="text_dim")),
        "numerical_dim": int(
            _get(32, "dims", "numerical", flat_key="numerical_dim")
        ),
        "hidden_dim": int(
            _get(256, "dims", "hidden", flat_key="encoder_hidden_dim")
        ),
        "output_dim": int(_get(128, "dims", "output", flat_key="state_dim")),
        "text_encoder_model": str(
            _get(
                "all-MiniLM-L6-v2",
                "text_encoder",
                "model",
                flat_key="text_encoder_model",
            )
        ),
        "text_encoder_local_files_only": bool(
            _get(
                False,
                "text_encoder",
                "local_files_only",
                flat_key="text_encoder_local_files_only",
            )
        ),
        "text_encoder_cache_dir": _get(
            None,
            "text_encoder",
            "cache_dir",
            flat_key="text_encoder_cache_dir",
        ),
        "text_encoder_fallback": str(
            _get(
                "hash",
                "text_encoder",
                "fallback",
                flat_key="text_encoder_fallback",
            )
        ),
        "input_variant": str(
            _get("full", "variants", "input", flat_key="state_encoder_input_variant")
        ),
        "context_variant": str(
            _get(
                "full",
                "variants",
                "context",
                flat_key="state_encoder_context_variant",
            )
        ),
        "distance_norm": float(
            _get(10.0, "normalization", "distance", flat_key="distance_norm")
        ),
        "count_norm": float(
            _get(10.0, "normalization", "count", flat_key="count_norm")
        ),
        "action_history_cap": float(
            _get(
                50.0,
                "normalization",
                "action_history_cap",
                flat_key="action_history_cap",
            )
        ),
        "fusion_dropout_rate": float(
            _get(
                0.1,
                "fusion",
                "dropout_rate",
                flat_key="fusion_dropout_rate",
            )
        ),
        "debug": bool(
            _get(
                config.get("state_encoder_debug", config.get("debug", False)),
                "debug",
                "enabled",
                flat_key="state_encoder_debug",
            )
        ),
        "debug_dir": _get(None, "debug", "dir", flat_key="state_encoder_debug_dir"),
        "debug_frequency": int(
            _get(1, "debug", "frequency", flat_key="state_encoder_debug_frequency")
        ),
        "debug_max_entries": int(
            _get(
                1000,
                "debug",
                "max_entries",
                flat_key="state_encoder_debug_max_entries",
            )
        ),
        "debug_log_state": bool(
            _get(True, "debug", "log_state", flat_key="state_encoder_debug_log_state")
        ),
        "debug_log_next_state": bool(
            _get(
                False,
                "debug",
                "log_next_state",
                flat_key="state_encoder_debug_log_next_state",
            )
        ),
        "debug_log_on_change": bool(
            _get(
                False,
                "debug",
                "log_on_change",
                flat_key="state_encoder_debug_log_on_change",
            )
        ),
        "debug_change_threshold": float(
            _get(
                0.0,
                "debug",
                "change_threshold",
                flat_key="state_encoder_debug_change_threshold",
            )
        ),
        "debug_text_max_len": int(
            _get(
                200,
                "debug",
                "text_max_len",
                flat_key="state_encoder_debug_text_max_len",
            )
        ),
        "debug_log_delta": bool(
            _get(
                True,
                "debug",
                "log_delta",
                flat_key="state_encoder_debug_log_delta",
            )
        ),
        "debug_log_task_context_once": bool(
            _get(
                True,
                "debug",
                "log_task_context_once",
                flat_key="state_encoder_debug_log_task_context_once",
            )
        ),
        "debug_log_full_features_first": bool(
            _get(
                True,
                "debug",
                "log_full_features_first",
                flat_key="state_encoder_debug_log_full_features_first",
            )
        ),
        "debug_key_feature_names": _get(
            None,
            "debug",
            "key_feature_names",
            flat_key="state_encoder_debug_key_feature_names",
        ),
        "debug_signature_mode": str(
            _get(
                "semantic",
                "debug",
                "signature_mode",
                flat_key="state_encoder_debug_signature_mode",
            )
        ),
        "debug_signature_feature_names": _get(
            None,
            "debug",
            "signature_feature_names",
            flat_key="state_encoder_debug_signature_feature_names",
        ),
    }

    if normalized["debug"] and not normalized["debug_dir"]:
        analysis_dir = config.get("analysis_save_dir")
        if analysis_dir:
            normalized["debug_dir"] = os.path.join(analysis_dir, "state_encoder")

    return normalized
