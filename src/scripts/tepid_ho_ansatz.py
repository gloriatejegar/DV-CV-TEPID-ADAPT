"""Shared unitary and thermal weights for a rank-m reference ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import numpy as np

import gates_opt

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class GateSpec:
    name: str
    modes: tuple[int, ...]
    num_params: int

    def as_tuple(self) -> tuple[str, list[int], int]:
        return (self.name, list(self.modes), self.num_params)


GATE_REGISTRY = {
    "R": gates_opt.rotation,
    "K": gates_opt.kerr,
    "CK": gates_opt.cross_kerr,
    "BS": gates_opt.beamsplitter,
    "BSU": gates_opt.beamsplitter_truncated_unitary,
    "SU": gates_opt.squeezing_truncated_unitary,
    "S2U": gates_opt.two_mode_squeezing_truncated_unitary,
}
GlobalGateBuilder = Callable[[jnp.ndarray], jnp.ndarray]


def _check_gate_name(name: str) -> str:
    key = str(name).upper()
    if key not in GATE_REGISTRY:
        raise ValueError(f"Unknown gate {name!r}. Add it to GATE_REGISTRY in tepid_ho_ansatz.py.")
    return key


def pool_tuples_to_specs(
    pool: Sequence[tuple[str, Sequence[int], int]],
    num_sites: int,
) -> list[GateSpec]:
    specs: list[GateSpec] = []

    for item in pool:
        if len(item) != 3:
            raise ValueError(
                f"Each pool entry must be (gate_name, target_modes, num_params). Got {item!r}."
            )

        name, targets, num_params = item
        key = _check_gate_name(name)
        modes = tuple(int(t) for t in targets)
        n_params = int(num_params)

        if len(modes) < 1:
            raise ValueError(f"Gate {key} must act on at least one mode.")
        if n_params < 1:
            raise ValueError(f"Gate {key} must have num_params >= 1.")
        if any(m < 0 or m >= num_sites for m in modes):
            raise ValueError(f"Gate {key} has invalid target(s) {modes} for num_sites={num_sites}.")
        if len(set(modes)) != len(modes):
            raise ValueError(f"Gate {key} cannot act twice on the same mode: {modes}.")

        specs.append(GateSpec(name=key, modes=modes, num_params=n_params))

    return specs


def softmax_mu(logits: jnp.ndarray) -> jnp.ndarray:
    """Global probability vector mu_k, normalized over k=0,...,m-1."""
    if logits.ndim != 1:
        raise ValueError(
            f"Original TEPID global logits must be 1D with shape (m,), got {logits.shape}."
        )
    return jax.nn.softmax(logits)


def canonical_weight_mode(weight_mode: str) -> str:
    """Normalize public spellings of the supported thermal-weight modes."""
    key = str(weight_mode).strip().lower().replace("-", "_")
    aliases = {
        "softmax": "joint_softmax",
        "joint_softmax": "joint_softmax",
        "spherical": "joint_spherical",
        "hyperspherical": "joint_spherical",
        "joint_spherical": "joint_spherical",
        "profile": "profiled",
        "profiled": "profiled",
        "ritz": "ritz_profiled",
        "ritz_profiled": "ritz_profiled",
    }
    if key not in aliases:
        raise ValueError(
            "weight_mode must be 'profiled', 'ritz_profiled', "
            "'joint_spherical', or 'joint_softmax'."
        )
    return aliases[key]


def hyperspherical_mu(angles: jnp.ndarray) -> jnp.ndarray:
    """Map ``m-1`` hyperspherical angles to ``m`` probabilities.

    This is the probability parametrization used by the public TEPID code:
    amplitudes are hyperspherical coordinates and probabilities are their
    squares.  It contains no softmax gauge direction.
    """
    if angles.ndim != 1:
        raise ValueError(f"angles must be 1D, got shape {angles.shape}.")
    remaining = jnp.asarray(1.0, dtype=jnp.float64)
    probabilities = []
    for angle_index in range(angles.shape[0]):
        angle = angles[angle_index]
        probabilities.append(remaining * jnp.cos(angle) ** 2)
        remaining = remaining * jnp.sin(angle) ** 2
    probabilities.append(remaining)
    return jnp.stack(probabilities)


def hyperspherical_angles_from_mu(mu: Sequence[float]) -> jnp.ndarray:
    """Return a stable inverse of :func:`hyperspherical_mu`."""
    probabilities = np.asarray(mu, dtype=float)
    if probabilities.ndim != 1 or probabilities.size < 1:
        raise ValueError("mu must be a nonempty 1D probability vector.")
    if np.any(probabilities < 0.0) or not np.all(np.isfinite(probabilities)):
        raise ValueError("mu must contain finite nonnegative values.")
    total = float(np.sum(probabilities))
    if total <= 0.0:
        raise ValueError("mu must have positive total weight.")
    probabilities = probabilities / total

    remaining = 1.0
    angles: list[float] = []
    for probability in probabilities[:-1]:
        conditional = 0.0 if remaining <= 0.0 else float(probability / remaining)
        conditional = float(np.clip(conditional, 0.0, 1.0))
        angles.append(float(np.arccos(np.sqrt(conditional))))
        remaining = max(0.0, remaining - float(probability))
    return jnp.asarray(angles, dtype=jnp.float64)


def weight_parameters_from_mu(
    mu: Sequence[float],
    weight_mode: str,
) -> jnp.ndarray:
    """Encode probabilities in the selected joint parametrization."""
    mode = canonical_weight_mode(weight_mode)
    probabilities = np.asarray(mu, dtype=float)
    probabilities = np.clip(probabilities, 1e-300, None)
    probabilities = probabilities / np.sum(probabilities)
    if mode in {"profiled", "ritz_profiled"}:
        return jnp.empty((0,), dtype=jnp.float64)
    if mode == "joint_spherical":
        return hyperspherical_angles_from_mu(probabilities)
    # Centering fixes a convenient representative of softmax's additive gauge.
    logits = np.log(probabilities)
    logits -= np.mean(logits)
    return jnp.asarray(logits, dtype=jnp.float64)


def mu_from_weight_parameters(
    weight_parameters: jnp.ndarray,
    weight_mode: str,
) -> jnp.ndarray:
    mode = canonical_weight_mode(weight_mode)
    if mode == "joint_softmax":
        return softmax_mu(weight_parameters)
    if mode == "joint_spherical":
        return hyperspherical_mu(weight_parameters)
    raise ValueError("Profiled weights depend on circuit-derived energies.")


@jax.jit
def entropy_from_mu(mu: jnp.ndarray, eps: float = 1e-15) -> jnp.ndarray:
    """Von Neumann entropy of rho_m, equal to -sum_k mu_k log(mu_k)."""
    mu_safe = jnp.clip(mu, eps, 1.0)
    return -jnp.sum(mu_safe * jnp.log(mu_safe))


def fock_index_from_occupations(occ: Sequence[int], cutoff: int) -> int:
    """
    Convert occupations (n0,n1,...,n_{Ns-1}) to a flat tensor-product index.

    Convention:
        index = (((n0)*cutoff + n1)*cutoff + n2) ...
    """
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if len(occ) < 1:
        raise ValueError("occ must contain at least one mode.")

    occupations = tuple(int(n) for n in occ)
    if any(n < 0 or n >= cutoff for n in occupations):
        raise ValueError(
            f"Occupations {occupations} are outside the local range 0 <= n < {cutoff}."
        )

    idx = 0
    for n in occupations:
        idx = idx * cutoff + n
    return int(idx)


def occupations_from_fock_index(index: int, cutoff: int, num_sites: int) -> tuple[int, ...]:
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    index = int(index)
    total_dim = cutoff**num_sites
    if index < 0 or index >= total_dim:
        raise ValueError(f"index must satisfy 0 <= index < {total_dim}; got {index}.")

    digits = [0] * num_sites
    x = index
    for site in range(num_sites - 1, -1, -1):
        digits[site] = x % cutoff
        x //= cutoff
    return tuple(digits)


def _energy_shell_states_recursive(
    num_sites: int,
    total_quanta: int,
    prefix: tuple[int, ...] = (),
) -> list[tuple[int, ...]]:
    """
    States with fixed total occupation.

    Deterministic order:
        num_sites=2, total=1 -> (1,0), (0,1)
        num_sites=2, total=2 -> (2,0), (1,1), (0,2)
    """
    if len(prefix) == num_sites - 1:
        return [prefix + (total_quanta,)]

    out: list[tuple[int, ...]] = []
    for n in range(total_quanta, -1, -1):
        out.extend(
            _energy_shell_states_recursive(
                num_sites=num_sites,
                total_quanta=total_quanta - n,
                prefix=prefix + (n,),
            )
        )
    return out


def default_c_states_energy_shells(
    m: int,
    cutoff: int,
    num_sites: int,
) -> list[tuple[int, ...]]:
    """
    First m global Fock states ordered by uncoupled-HO energy shells.

    This is the most natural default for a thermal-state calculation because
    low-energy states dominate at low temperature.
    """
    if m < 1:
        raise ValueError("m must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")

    total_dim = cutoff**num_sites
    if m > total_dim:
        raise ValueError(f"m={m} exceeds total Hilbert dimension {total_dim}.")

    states: list[tuple[int, ...]] = []
    max_total = num_sites * (cutoff - 1)

    for total in range(max_total + 1):
        for occ in _energy_shell_states_recursive(num_sites, total):
            if all(0 <= n < cutoff for n in occ):
                states.append(occ)
                if len(states) == m:
                    return states

    raise RuntimeError("Failed to generate enough c_states. This should not happen.")


def default_c_states_first_mode(
    m: int,
    cutoff: int,
    num_sites: int,
) -> list[tuple[int, ...]]:
    """
    Optional non-energy-shell convention:
        c_k = |k,0,0,...,0>.

    This is usually worse for thermal HO calculations because it skips
    low-energy states on the other modes.
    """
    if m < 1:
        raise ValueError("m must be >= 1.")
    if m > cutoff:
        raise ValueError(
            f"For c_k=|k,0,0,...>, m cannot exceed the local cutoff. Got m={m}, cutoff={cutoff}."
        )
    states = []
    for k in range(m):
        occ = [0] * num_sites
        occ[0] = k
        states.append(tuple(occ))
    return states


def c_states_to_indices(
    c_states: Sequence[Sequence[int]],
    cutoff: int,
    num_sites: int,
) -> jnp.ndarray:
    indices: list[int] = []
    seen: set[int] = set()

    for state in c_states:
        occ = tuple(int(x) for x in state)
        if len(occ) != num_sites:
            raise ValueError(f"Each c_state must have length {num_sites}. Got {occ}.")
        if any(n < 0 or n >= cutoff for n in occ):
            raise ValueError(f"Invalid c_state {occ} for cutoff={cutoff}.")

        idx = fock_index_from_occupations(occ, cutoff)
        if idx in seen:
            raise ValueError(f"Duplicate c_state detected: {occ}.")
        seen.add(idx)
        indices.append(idx)

    return jnp.array(indices, dtype=jnp.int32)


def initial_state_ensemble_from_indices(
    c_indices: jnp.ndarray,
    total_dim: int,
) -> jnp.ndarray:
    """Return retained computational states as columns of a dense array."""
    if c_indices.ndim != 1:
        raise ValueError(f"c_indices must be 1D, got shape {c_indices.shape}.")
    columns = jnp.arange(c_indices.shape[0], dtype=jnp.int32)
    return (
        jnp.zeros((total_dim, c_indices.shape[0]), dtype=jnp.complex128)
        .at[c_indices, columns]
        .set(1.0)
    )


def gate_matrix(gate: GateSpec, params: jnp.ndarray, cutoff: int) -> jnp.ndarray:
    name = _check_gate_name(gate.name)
    fn = GATE_REGISTRY[name]

    if fn is None:
        raise ValueError(
            f"Gate {name} is a global macro-operator and requires a runtime global_gate_builder."
        )

    if params.shape[0] != gate.num_params:
        raise ValueError(
            f"Gate {name} expects {gate.num_params} parameter(s), got {params.shape[0]}."
        )

    if gate.num_params == 1:
        return fn(params[0], cutoff)
    if gate.num_params == 2:
        return fn(params[0], params[1], cutoff)

    return fn(*[params[i] for i in range(gate.num_params)], cutoff)


def embedded_gate_matrix(
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
) -> jnp.ndarray:
    """Return either a runtime global macro or an embedded local gate."""
    builders = {} if global_gate_builders is None else global_gate_builders
    if gate.name in builders:
        full_u = builders[gate.name](params)
        expected_dim = cutoff**num_sites if subspace_indices is None else len(subspace_indices)
        if full_u.shape != (expected_dim, expected_dim):
            raise ValueError(
                f"Global gate {gate.name} returned shape {full_u.shape}; "
                f"expected {(expected_dim, expected_dim)}."
            )
        return jnp.asarray(full_u, dtype=jnp.complex128)

    local_u = gate_matrix(gate, params, cutoff)
    return (
        embed_gate(local_u, cutoff, num_sites, gate.modes)
        if subspace_indices is None
        else embed_gate_in_subspace(local_u, cutoff, num_sites, gate.modes, subspace_indices)
    )


def _digits_from_index(index: int, cutoff: int, num_sites: int) -> list[int]:
    return list(occupations_from_fock_index(index, cutoff, num_sites))


def _index_from_digits(digits: Sequence[int], cutoff: int) -> int:
    return fock_index_from_occupations(digits, cutoff)


def _local_index(digits: Sequence[int], modes: Sequence[int], cutoff: int) -> int:
    out = 0
    for mode in modes:
        out = out * cutoff + int(digits[mode])
    return out


def embedding_indices(
    cutoff: int,
    num_sites: int,
    modes: Sequence[int],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Indices used to embed a local gate into the full Hilbert space."""
    modes = tuple(int(m) for m in modes)
    dim = cutoff**num_sites
    local_dim = cutoff ** len(modes)

    rows: list[int] = []
    cols: list[int] = []
    locs: list[int] = []

    for col in range(dim):
        in_digits = _digits_from_index(col, cutoff, num_sites)
        local_col = _local_index(in_digits, modes, cutoff)

        for local_row in range(local_dim):
            out_digits = list(in_digits)
            lr_digits = _digits_from_index(local_row, cutoff, len(modes))

            for mpos, mode in enumerate(modes):
                out_digits[mode] = lr_digits[mpos]

            row = _index_from_digits(out_digits, cutoff)
            rows.append(row)
            cols.append(col)
            locs.append(local_row * local_dim + local_col)

    return (
        jnp.array(rows, dtype=jnp.int32),
        jnp.array(cols, dtype=jnp.int32),
        jnp.array(locs, dtype=jnp.int32),
    )


def embed_gate(
    local_u: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    modes: Sequence[int],
) -> jnp.ndarray:
    dim = cutoff**num_sites
    modes = tuple(int(m) for m in modes)
    expected_local_dim = cutoff ** len(modes)

    if local_u.shape != (expected_local_dim, expected_local_dim):
        raise ValueError(
            f"Local gate acting on modes {modes} should have shape "
            f"({expected_local_dim}, {expected_local_dim}), got {local_u.shape}."
        )

    rows, cols, locs = embedding_indices(cutoff, num_sites, modes)
    values = jnp.ravel(local_u)[locs]
    return jnp.zeros((dim, dim), dtype=jnp.complex128).at[rows, cols].set(values)


@lru_cache(maxsize=None)
def _subspace_embedding_indices(
    cutoff: int,
    num_sites: int,
    modes: tuple[int, ...],
    subspace_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Sparse embedding map restricted to an invariant computational subspace."""
    local_dim = cutoff ** len(modes)
    position = {full_index: pos for pos, full_index in enumerate(subspace_indices)}
    rows: list[int] = []
    cols: list[int] = []
    locs: list[int] = []
    for subspace_col, full_col in enumerate(subspace_indices):
        in_digits = _digits_from_index(full_col, cutoff, num_sites)
        local_col = _local_index(in_digits, modes, cutoff)
        for local_row in range(local_dim):
            out_digits = list(in_digits)
            local_digits = _digits_from_index(local_row, cutoff, len(modes))
            for mode_position, mode in enumerate(modes):
                out_digits[mode] = local_digits[mode_position]
            full_row = _index_from_digits(out_digits, cutoff)
            if full_row in position:
                rows.append(position[full_row])
                cols.append(subspace_col)
                locs.append(local_row * local_dim + local_col)
    # Cache only ordinary Python values. Caching JAX arrays while tracing can
    # leak tracers across independently compiled objective functions.
    return tuple(rows), tuple(cols), tuple(locs)


def embed_gate_in_subspace(
    local_u: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    modes: Sequence[int],
    subspace_indices: tuple[int, ...],
) -> jnp.ndarray | jsparse.BCOO:
    """Embed a number-conserving local gate directly in a fixed-N subspace.

    Larger canonical sectors use a differentiable BCOO matrix.  The embedded
    gate is block sparse because a local number-conserving operation connects
    only configurations with identical occupations on untouched modes.  This
    avoids materializing a new dense ``d x d`` matrix for every gate at every
    objective evaluation in the high-filling calculations.
    """
    modes_tuple = tuple(int(mode) for mode in modes)
    rows_raw, cols_raw, locs_raw = _subspace_embedding_indices(
        cutoff,
        num_sites,
        modes_tuple,
        tuple(int(index) for index in subspace_indices),
    )
    rows = jnp.asarray(rows_raw, dtype=jnp.int32)
    cols = jnp.asarray(cols_raw, dtype=jnp.int32)
    locs = jnp.asarray(locs_raw, dtype=jnp.int32)
    values = jnp.ravel(local_u)[locs]
    subspace_dim = len(subspace_indices)
    if subspace_dim >= 256:
        indices = jnp.stack((rows, cols), axis=1)
        return jsparse.BCOO((values, indices), shape=(subspace_dim, subspace_dim))
    return jnp.zeros((subspace_dim, subspace_dim), dtype=jnp.complex128).at[rows, cols].set(values)


def apply_gate_to_state_ensemble(
    states: jnp.ndarray,
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    eps: float = 1e-15,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
    evolution_mode: str = "materialized",
) -> jnp.ndarray:
    """Apply one gate to an ensemble stored as ``(dimension, rank)`` columns."""
    if states.ndim != 2:
        raise ValueError(f"states must have shape (dimension, rank), got {states.shape}.")
    if evolution_mode != "materialized":
        raise ValueError("Use materialized gate matrices.")
    full_u = embedded_gate_matrix(
        gate,
        params,
        cutoff,
        num_sites,
        subspace_indices=subspace_indices,
        global_gate_builders=global_gate_builders,
    )
    new_states = full_u @ states
    norms = jnp.linalg.norm(new_states, axis=0)
    safe_norms = jnp.where(norms > eps, norms, 1.0)
    return new_states / safe_norms[jnp.newaxis, :]


def apply_circuit_to_state_ensemble(
    states0: jnp.ndarray,
    selected_gates: Sequence[GateSpec],
    theta_params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
    evolution_mode: str = "materialized",
) -> jnp.ndarray:
    """Apply a circuit once to all retained reference states."""
    states = states0
    pos = 0
    for gate in selected_gates:
        gate_params = theta_params[pos : pos + gate.num_params]
        states = apply_gate_to_state_ensemble(
            states=states,
            gate=gate,
            params=gate_params,
            cutoff=cutoff,
            num_sites=num_sites,
            subspace_indices=subspace_indices,
            global_gate_builders=global_gate_builders,
            evolution_mode=evolution_mode,
        )
        pos += gate.num_params
    if pos != theta_params.shape[0]:
        raise ValueError(f"Unused theta parameters: consumed {pos}, got {theta_params.shape[0]}.")
    return states
