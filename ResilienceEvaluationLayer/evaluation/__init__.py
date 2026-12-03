# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Evaluation exports loaded when their runtime is requested."""

from importlib import import_module


_EXPORTS = {
    "EvaluationRunner": "runtime.runner",
    "CentralizedEvaluationRunner": "runtime.centralized",
    "DecentralizedEvaluationRunner": "runtime.decentralized",
    "BaseCritic": "critic.a2c",
    "A2CCritic": "critic.a2c",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
