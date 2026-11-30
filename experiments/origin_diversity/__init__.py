"""Lazy semantic access to the origin-diversity contracts and orchestration.

Attributes return original backend modules. Importing this namespace does not
load policies, simulator state or experiment artifacts. Canonical backend paths
remain fixed because historical protocols bind source bytes. Use attribute
imports, not dotted submodule imports. This adds no CLI or execution permission.
"""
from importlib import import_module
from types import MappingProxyType

MODULES = MappingProxyType({'contracts': 'phase8.diversity_contract_v1', 'training': 'phase8.diversity_launcher_v1', 'evaluation': 'phase8.development_evaluator_v1', 'development_reuse': 'phase8.development_reuse_v1', 'development_wave': 'phase8.development_wave_v2', 'event_admission': 'phase8.event_admission_v2', 'combat_admission': 'phase8.combat_admission_v1', 'recovery_state': 'phase8.recovery_state_v1', 'recovery': 'phase8.recovery_launcher_v1', 'replacement_wave': 'phase8.replacement_wave_v1'})
__all__ = tuple(MODULES)


def __getattr__(name):
    if name not in MODULES:
        raise AttributeError(f"{__name__!r} has no attribute {name!r}")
    module = import_module(MODULES[name])
    globals()[name] = module
    return module


def __dir__():
    return sorted(set(globals()) | set(MODULES))
