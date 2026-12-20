"""Hamiltonians, references, gate pools and rescue blocks for the four models."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from .base import ModelComponents, resolved_parameters


_MODEL_MODULES = {
    "bh": "bh",
    "bkc_kerr": "bkc_kerr",
    "jch": "jch",
    "pf": "pf",
}

_ALIASES = {
    "bose_hubbard": "bh",
    "bkc_plus_kerr": "bkc_kerr",
    "jaynes_cummings_hubbard": "jch",
    "pauli_fierz": "pf",
    "pauli_fierz_h2": "pf",
}


def available_models(*, include_aliases: bool = False) -> tuple[str, ...]:
    """Return canonical identifiers, optionally including accepted aliases."""
    names = tuple(_MODEL_MODULES)
    return names + tuple(_ALIASES) if include_aliases else names


def canonical_model_name(model: str) -> str:
    key = str(model).strip().lower().replace("-", "_").replace("+", "_")
    key = _ALIASES.get(key, key)
    if key not in _MODEL_MODULES:
        raise ValueError(f"Unknown model {model!r}; choose one of {', '.join(available_models())}.")
    return key


def _module(model: str):
    return import_module(f".{_MODEL_MODULES[canonical_model_name(model)]}", __name__)


def model_defaults(model: str) -> dict[str, Any]:
    """Return a fresh, flat parameter dictionary including rank and beta."""
    return dict(_module(model).DEFAULTS)


def build_components(
    model: str,
    params: Mapping[str, Any],
    rank: int,
) -> ModelComponents:
    """Build the selected finite model without altering shared optimizer policy.

    ``params`` contains model-specific keys only. ``rank`` and ``beta`` are
    run-level settings: use :func:`model_defaults` to obtain their defaults,
    then pass them separately. Unexpected model keys are errors, not ignored.
    """
    canonical = canonical_model_name(model)
    module = _module(canonical)
    resolved = resolved_parameters(module.DEFAULTS, params)
    components = module.build(resolved, rank)
    if components.name != canonical:
        raise RuntimeError("Model adapter returned the wrong canonical identity.")
    return components


__all__ = [
    "ModelComponents",
    "available_models",
    "canonical_model_name",
    "model_defaults",
    "build_components",
]
