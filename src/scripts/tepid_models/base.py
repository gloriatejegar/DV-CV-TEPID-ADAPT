"""Finite-sector model inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from typing import Any, Callable, Mapping, Sequence


Gate = tuple[str, list[int], int]


@dataclass(frozen=True)
class ModelComponents:
    """A complete finite-sector model for one retained rank.

    ``cutoff_N`` and ``num_sites`` describe the optimizer's computational
    encoding. Hybrid models use one flattened register and global gate
    builders; its cutoff is the encoded sector dimension minus one.
    """

    name: str
    family: str
    default_max_gates: int | None
    hamiltonian: Any
    cutoff_N: int
    num_sites: int
    c_states: Sequence[Sequence[int]]
    gate_pool: Sequence[Gate]
    fallback_block: Sequence[Gate] | None = None
    simulation_basis_states: Sequence[Sequence[int]] | None = None
    global_gate_builders: Mapping[str, Callable] = field(default_factory=dict)
    gate_native_costs: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in {"bosonic", "hybrid"}:
            raise ValueError("Model family must be bosonic or hybrid.")
        if self.default_max_gates is not None:
            raise ValueError("Active models must default to unbounded gate growth.")
        if self.cutoff_N < 0 or self.num_sites < 1 or not self.c_states:
            raise ValueError("Model encoding and reference set must be nonempty.")
        if not self.gate_pool:
            raise ValueError("A model must provide a symmetry-preserving pool.")
        if self.fallback_block is not None:
            pool_keys = {(name, tuple(targets), n) for name, targets, n in self.gate_pool}
            if not all(
                (name, tuple(targets), n) in pool_keys for name, targets, n in self.fallback_block
            ):
                raise ValueError("Every rescue-block operation must belong to the model pool.")


def resolved_parameters(defaults: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a model's parameters while rejecting typos and run-level keys."""
    allowed = set(defaults) - {"rank", "beta"}
    unexpected = sorted(set(params) - allowed)
    if unexpected:
        raise ValueError(f"Unknown model parameter(s): {', '.join(unexpected)}")
    for key, value in params.items():
        expected = defaults[key]
        if isinstance(expected, bool):
            valid = isinstance(value, bool)
        elif isinstance(expected, int):
            valid = isinstance(value, Integral) and not isinstance(value, bool)
        elif isinstance(expected, float):
            valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        elif isinstance(expected, str):
            valid = isinstance(value, str)
        else:
            valid = True
        if not valid:
            raise ValueError(f"Invalid value for model parameter {key!r}: {value!r}.")
    answer = {key: value for key, value in defaults.items() if key in allowed}
    answer.update(params)
    return answer


def checked_rank(rank: int, dimension: int) -> int:
    if isinstance(rank, bool) or int(rank) != rank or not 1 <= rank <= dimension:
        raise ValueError(f"rank must be an integer in 1..{dimension}.")
    return int(rank)
