"""Learned evaluator, model assets, and Judge implementations."""
from importlib import import_module

__all__ = ["BaseCritic", "A2CCritic"]

def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module(__name__ + ".a2c"), name)
    globals()[name] = value
    return value
