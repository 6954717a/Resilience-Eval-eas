"""Load public runtime capabilities when requested; configuration stays lightweight."""
from importlib import import_module

_EXPORTS = {'StateEncoder': 'state_encoder', 'ValueNetwork': 'value_network'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
