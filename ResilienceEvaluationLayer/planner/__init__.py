# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the MIT license in the repository root.
"""Load planner implementations when their public class is requested."""

from importlib import import_module

_EXPORTS = {
    "CentralizedLLMPlanner": "centralized_llm_planner",
    "LLMPlanner": "llm_planner",
    "Planner": "planner",
    "ScriptedCentralizedPlanner": "scripted_centralized_planner",
    "ThoughtlessLLMPlanner": "thoughtless_llm_planner",
    "ZeroShotReactPlanner": "zero_shot_react_planner",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
