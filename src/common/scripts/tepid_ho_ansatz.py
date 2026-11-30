"""
tepid_ho_ansatz.py

Original TEPID-style GLOBAL-rank ansatz utilities.

This file implements the reference mixed state used in TEPID-ADAPT:

    rho_m = sum_{k=0}^{m-1} mu_k |c_k><c_k|,

where each |c_k> is one GLOBAL computational/Fock basis state of the full
multimode Hilbert space.

Important:
    m is the GLOBAL TEPID rank, not a local per-site cutoff rank.

For example, with num_sites=2, cutoff_N=3, cutoff=4, and m=10, the default
energy-shell c-states are

    c0 = |0,0>
    c1 = |1,0>
    c2 = |0,1>
    c3 = |2,0>
    c4 = |1,1>
    c5 = |0,2>
    c6 = |3,0>
    c7 = |2,1>
    c8 = |1,2>
    c9 = |0,3>

so degenerate states such as |1,0> and |0,1> have separate probabilities
mu_1 and mu_2, as in the paper's rho_m = sum_k mu_k |c_k><c_k|.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Callable, Iterable, Mapping, Sequence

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
    "D": gates_opt.displacement,
    "S": gates_opt.squeezing,
    "SU": gates_opt.squeezing_truncated_unitary,
    "BS": gates_opt.beamsplitter,
    "BSU": gates_opt.beamsplitter_truncated_unitary,
    "BSY": gates_opt.beamsplitter_y,
    "BSX": gates_opt.beamsplitter_x,
    "PBY": gates_opt.pair_hopping_y,
    "PBX": gates_opt.pair_hopping_x,
    "DH0Y": gates_opt.density_hopping_0y,
    "DH0X": gates_opt.density_hopping_0x,
    "DH1Y": gates_opt.density_hopping_1y,
    "DH1X": gates_opt.density_hopping_1x,
    "CK": gates_opt.cross_kerr,
    "S2": gates_opt.two_mode_squeezing,
    "S2U": gates_opt.two_mode_squeezing_truncated_unitary,
    # Hybrid qubit--boson gates.  Their dimensions depend on both the qubit
    # and bosonic cutoff, so dedicated Jaynes--Cummings drivers provide them
    # through ``global_gate_builders``.
    "JCN": None,
    "JCZ": None,
    "JCRX": None,
    "JCRY": None,
    "JCBX": None,
    "JCBY": None,
    "JCQX": None,
    "JCQY": None,
    # Model-dependent, full-sector macro-operators.  Their differentiable
    # matrix builders are supplied by the optimizer/experiment at runtime.
    "AGP1": None,
    "AGPED": None,
}

GlobalGateBuilder = Callable[[jnp.ndarray], jnp.ndarray]


MATRIX_FREE_GATE_NAMES = frozenset(
    {
        "R",
        "K",
        "CK",
        "BS",
        "BSY",
        "BSX",
        "PBY",
        "PBX",
        "DH0Y",
        "DH0X",
        "DH1Y",
        "DH1X",
    }
)


def register_compiled_pair_hopping_gate(name: str, repetitions: int) -> str:
    """Register a fixed-repetition compiled PBY builder for one experiment.

    Different PBY occurrences may use different product-formula repetition
    counts while retaining one variational angle each.  Registration is
    explicit so the standard operator pools and their published names remain
    unchanged.
    """
    key = str(name).upper()
    count = int(repetitions)
    if count < 1:
        raise ValueError("repetitions must be positive.")
    if not key.startswith("PBYC"):
        raise ValueError("Compiled pair-gate names must start with 'PBYC'.")

    def builder(theta, cutoff):
        return gates_opt.pair_hopping_y_compiled(
            theta,
            cutoff,
            repetitions=count,
        )

    GATE_REGISTRY[key] = builder
    return key


def _check_gate_name(name: str) -> str:
    key = str(name).upper()
    if key not in GATE_REGISTRY:
        raise ValueError(
            f"Unknown gate {name!r}. Add it to GATE_REGISTRY in tepid_ho_ansatz.py."
        )
    return key


def pool_tuples_to_specs(
    pool: Sequence[tuple[str, Sequence[int], int]],
    num_sites: int,
) -> list[GateSpec]:
    specs: list[GateSpec] = []

    for item in pool:
        if len(item) != 3:
            raise ValueError(
                "Each pool entry must be (gate_name, target_modes, num_params). "
                f"Got {item!r}."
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
            raise ValueError(
                f"Gate {key} has invalid target(s) {modes} for num_sites={num_sites}."
            )
        if len(set(modes)) != len(modes):
            raise ValueError(f"Gate {key} cannot act twice on the same mode: {modes}.")

        specs.append(GateSpec(name=key, modes=modes, num_params=n_params))

    return specs


def make_pool(
    num_sites: int,
    gate_specs: str | Iterable[tuple[str, int]] = "R:1",
) -> list[GateSpec]:
    one_mode_default = {"R", "K", "D", "S"}
    two_mode_default = {
        "BS", "BSY", "BSX", "PBY", "PBX",
        "DH0Y", "DH0X", "DH1Y", "DH1X", "CK", "S2",
    }

    if isinstance(gate_specs, str):
        parsed: list[tuple[str, int]] = []
        for token in gate_specs.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                raise ValueError(
                    "String gate_specs must use 'NAME:NUM_PARAMS', e.g. 'R:1,BS:2'."
                )
            name, npar = token.split(":", 1)
            parsed.append((name.strip().upper(), int(npar)))
    else:
        parsed = [(str(name).upper(), int(npar)) for name, npar in gate_specs]

    tuples: list[tuple[str, list[int], int]] = []

    for name, npar in parsed:
        key = _check_gate_name(name)

        if key in one_mode_default:
            tuples.extend((key, [i], npar) for i in range(num_sites))
        elif key in two_mode_default:
            tuples.extend((key, [i, j], npar) for i, j in combinations(range(num_sites), 2))
        else:
            raise ValueError(
                f"make_pool does not know the default target pattern for gate {key}. "
                "Define this gate explicitly in gate_pools.py instead."
            )

    return pool_tuples_to_specs(tuples, num_sites)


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
            f"Occupations {occupations} are outside the local range "
            f"0 <= n < {cutoff}."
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
    total_dim = cutoff ** num_sites
    if index < 0 or index >= total_dim:
        raise ValueError(
            f"index must satisfy 0 <= index < {total_dim}; got {index}."
        )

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

    total_dim = cutoff ** num_sites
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
            "For c_k=|k,0,0,...>, m cannot exceed the local cutoff. "
            f"Got m={m}, cutoff={cutoff}."
        )
    states = []
    for k in range(m):
        occ = [0] * num_sites
        occ[0] = k
        states.append(tuple(occ))
    return states


def default_c_states_fixed_number(
    num_bosons: int,
    cutoff: int,
    num_sites: int,
) -> list[tuple[int, ...]]:
    """Return all global Fock states with a fixed total boson number."""
    if num_bosons < 0:
        raise ValueError("num_bosons must be >= 0.")
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    if num_bosons > num_sites * (cutoff - 1):
        raise ValueError(
            f"num_bosons={num_bosons} cannot fit in num_sites={num_sites} "
            f"with cutoff={cutoff}."
        )

    states = [
        occ
        for occ in _energy_shell_states_recursive(num_sites, num_bosons)
        if all(0 <= n < cutoff for n in occ)
    ]
    if not states:
        raise ValueError("The requested fixed-number sector is empty.")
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


def initial_density_matrix_from_indices(
    mu: jnp.ndarray,
    c_indices: jnp.ndarray,
    total_dim: int,
) -> jnp.ndarray:
    """rho_m = sum_k mu_k |c_k><c_k| as a full matrix."""
    if mu.ndim != 1:
        raise ValueError(f"mu must be 1D with shape (m,), got {mu.shape}.")
    if mu.shape[0] != c_indices.shape[0]:
        raise ValueError(
            f"mu length {mu.shape[0]} does not match number of c states {c_indices.shape[0]}."
        )

    diag = jnp.zeros(total_dim, dtype=jnp.float64).at[c_indices].set(mu)
    return jnp.diag(diag).astype(jnp.complex128)


def initial_state_ensemble_from_indices(
    c_indices: jnp.ndarray,
    total_dim: int,
) -> jnp.ndarray:
    """Return retained computational states as columns of a dense array."""
    if c_indices.ndim != 1:
        raise ValueError(f"c_indices must be 1D, got shape {c_indices.shape}.")
    columns = jnp.arange(c_indices.shape[0], dtype=jnp.int32)
    return jnp.zeros(
        (total_dim, c_indices.shape[0]), dtype=jnp.complex128
    ).at[c_indices, columns].set(1.0)


def gate_matrix(gate: GateSpec, params: jnp.ndarray, cutoff: int) -> jnp.ndarray:
    name = _check_gate_name(gate.name)
    fn = GATE_REGISTRY[name]

    if fn is None:
        raise ValueError(
            f"Gate {name} is a global macro-operator and requires a runtime "
            "global_gate_builder."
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
        expected_dim = (
            cutoff**num_sites
            if subspace_indices is None
            else len(subspace_indices)
        )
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
        else embed_gate_in_subspace(
            local_u, cutoff, num_sites, gate.modes, subspace_indices
        )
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
    dim = cutoff ** num_sites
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
    dim = cutoff ** num_sites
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
    return jnp.zeros(
        (subspace_dim, subspace_dim), dtype=jnp.complex128
    ).at[rows, cols].set(values)


@lru_cache(maxsize=None)
def _matrix_free_basis(
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Computational occupations used by matrix-free gate actions."""
    indices = (
        tuple(range(cutoff**num_sites))
        if subspace_indices is None
        else tuple(int(index) for index in subspace_indices)
    )
    return tuple(
        occupations_from_fock_index(index, cutoff, num_sites)
        for index in indices
    )


def _matrix_free_diagonal(
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None,
) -> jnp.ndarray | None:
    """Return the generator diagonal for an exactly applied phase gate."""
    occupations = _matrix_free_basis(
        cutoff, num_sites, subspace_indices
    )
    if gate.name == "R":
        diagonal = [occupation[gate.modes[0]] for occupation in occupations]
    elif gate.name == "K":
        diagonal = [occupation[gate.modes[0]] ** 2 for occupation in occupations]
    elif gate.name == "CK":
        first, second = gate.modes
        diagonal = [
            occupation[first] * occupation[second]
            for occupation in occupations
        ]
    else:
        return None
    return jnp.asarray(diagonal, dtype=jnp.float64) * params[0]


@lru_cache(maxsize=None)
def _transfer_pattern(
    cutoff: int,
    num_sites: int,
    modes: tuple[int, int],
    subspace_indices: tuple[int, ...] | None,
    transfer_order: int,
    assisted_mode: int | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Sparse entries of one directed bosonic transfer operator.

    The returned operator moves ``transfer_order`` bosons from the second
    requested mode to the first.  Density-assisted hopping additionally
    inserts the requested number operator between annihilation and creation.
    """
    occupations = _matrix_free_basis(
        cutoff, num_sites, subspace_indices
    )
    position = {occupation: index for index, occupation in enumerate(occupations)}
    first, second = modes
    rows: list[int] = []
    columns: list[int] = []
    coefficients: list[float] = []
    for column, occupation in enumerate(occupations):
        source_first = occupation[first]
        source_second = occupation[second]
        if (
            source_second < transfer_order
            or source_first + transfer_order >= cutoff
        ):
            continue
        target = list(occupation)
        target[first] += transfer_order
        target[second] -= transfer_order
        target_tuple = tuple(target)
        if target_tuple not in position:
            continue

        coefficient = 1.0
        for offset in range(transfer_order):
            coefficient *= np.sqrt(
                (source_first + offset + 1) * (source_second - offset)
            )
        if assisted_mode == 0:
            coefficient *= source_first
        elif assisted_mode == 1:
            coefficient *= source_second - 1
        rows.append(position[target_tuple])
        columns.append(column)
        coefficients.append(float(coefficient))
    return tuple(rows), tuple(columns), tuple(coefficients)


def sparse_gate_generator(
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
) -> tuple[jsparse.BCOO, jnp.ndarray]:
    """Build a sparse anti-Hermitian generator and its scalar amplitude.

    This covers the number-conserving Bose--Hubbard ADAPT pools.  The global
    unitary is never formed: callers apply its exponential directly to state
    vectors with :func:`sparse_expm_action`.
    """
    if gate.name not in MATRIX_FREE_GATE_NAMES:
        raise ValueError(
            f"Gate {gate.name!r} has no sparse matrix-free generator."
        )
    if params.shape[0] != gate.num_params:
        raise ValueError(
            f"Gate {gate.name} expects {gate.num_params} parameter(s), "
            f"got {params.shape[0]}."
        )
    dimension = len(
        _matrix_free_basis(cutoff, num_sites, subspace_indices)
    )
    diagonal = _matrix_free_diagonal(
        gate, params, cutoff, num_sites, subspace_indices
    )
    if diagonal is not None:
        indices = jnp.arange(dimension, dtype=jnp.int32)
        coordinates = jnp.stack((indices, indices), axis=1)
        occupations = _matrix_free_basis(
            cutoff, num_sites, subspace_indices
        )
        if gate.name == "R":
            base = [occupation[gate.modes[0]] for occupation in occupations]
        elif gate.name == "K":
            base = [
                occupation[gate.modes[0]] ** 2
                for occupation in occupations
            ]
        else:
            first, second = gate.modes
            base = [
                occupation[first] * occupation[second]
                for occupation in occupations
            ]
        data = 1j * jnp.asarray(base, dtype=jnp.float64)
        return (
            jsparse.BCOO((data, coordinates), shape=(dimension, dimension)),
            params[0],
        )

    if gate.name in {"BS", "BSY", "BSX"}:
        transfer_order = 1
        assisted_mode = None
        if gate.name == "BS":
            amplitude, phase = params[0], params[1]
        elif gate.name == "BSY":
            amplitude, phase = params[0], jnp.asarray(0.0)
        else:
            amplitude, phase = params[0], jnp.asarray(0.5 * jnp.pi)
        quadrature = "phase"
    elif gate.name in {"PBY", "PBX"}:
        transfer_order = 2
        assisted_mode = None
        amplitude = params[0]
        phase = jnp.asarray(0.0)
        quadrature = "y" if gate.name.endswith("Y") else "x"
    else:
        transfer_order = 1
        assisted_mode = 0 if gate.name.startswith("DH0") else 1
        amplitude = params[0]
        phase = jnp.asarray(0.0)
        quadrature = "y" if gate.name.endswith("Y") else "x"

    rows, columns, coefficients = _transfer_pattern(
        cutoff,
        num_sites,
        tuple(gate.modes),
        subspace_indices,
        transfer_order,
        assisted_mode,
    )
    forward_rows = jnp.asarray(rows, dtype=jnp.int32)
    forward_columns = jnp.asarray(columns, dtype=jnp.int32)
    coefficients_array = jnp.asarray(coefficients, dtype=jnp.complex128)
    if quadrature == "phase":
        # Match gates_opt.beamsplitter's established Fock-basis convention.
        forward_data = -jnp.exp(-1j * phase) * coefficients_array
        backward_data = jnp.exp(1j * phase) * coefficients_array
    elif quadrature == "y":
        forward_data = coefficients_array
        backward_data = -coefficients_array
    else:
        forward_data = 1j * coefficients_array
        backward_data = 1j * coefficients_array
    coordinates = jnp.concatenate(
        (
            jnp.stack((forward_rows, forward_columns), axis=1),
            jnp.stack((forward_columns, forward_rows), axis=1),
        ),
        axis=0,
    )
    data = jnp.concatenate((forward_data, backward_data))
    return (
        jsparse.BCOO((data, coordinates), shape=(dimension, dimension)),
        amplitude,
    )


def zero_parameter_gate_tangents(
    states: jnp.ndarray,
    gate: GateSpec,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
) -> jnp.ndarray:
    """Return exact state tangents for a matrix-free gate at zero parameters.

    The result has shape ``(dimension, rank, gate.num_params)`` and evaluates
    ``d[U(params) states]/d params`` at the identity.  It is intended for
    ADAPT pool screening, where differentiating the complete sparse Taylor
    exponential is unnecessary.  For the two-parameter beam splitter the
    phase direction is null at zero mixing angle, as required by its polar
    parameterization.
    """
    if gate.name not in MATRIX_FREE_GATE_NAMES:
        raise ValueError(
            f"Gate {gate.name!r} has no analytic matrix-free zero tangent."
        )
    if states.ndim != 2:
        raise ValueError(
            f"states must have shape (dimension, rank), got {states.shape}."
        )
    if gate.name == "BS":
        if gate.num_params != 2:
            raise ValueError("BS must have two parameters.")
        probe = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
        generator, _ = sparse_gate_generator(
            gate,
            probe,
            cutoff,
            num_sites,
            subspace_indices=subspace_indices,
        )
        amplitude_tangent = _portable_bcoo_matmat(generator, states)
        return jnp.stack(
            (amplitude_tangent, jnp.zeros_like(amplitude_tangent)), axis=-1
        )
    if gate.num_params != 1:
        raise ValueError(
            f"Analytic zero tangents are unavailable for {gate.name} with "
            f"{gate.num_params} parameters."
        )
    generator, _ = sparse_gate_generator(
        gate,
        jnp.ones((1,), dtype=jnp.float64),
        cutoff,
        num_sites,
        subspace_indices=subspace_indices,
    )
    return _portable_bcoo_matmat(generator, states)[..., jnp.newaxis]


def _portable_bcoo_matmat(
    matrix: jsparse.BCOO,
    dense: jnp.ndarray,
) -> jnp.ndarray:
    """Multiply a rank-two BCOO matrix by dense columns using JAX primitives.

    ``jax.experimental.sparse`` is suitable for storing the operator, but its
    generic ``BCOO @ dense`` lowering can create a separate CPU fusion symbol
    for every occurrence in a large, differentiated ADAPT circuit.  Some JAX/
    XLA releases then fail while linking the growing executable.  A direct COO
    gather/scatter is mathematically identical, remains sparse and
    differentiable, and lowers through stable core JAX primitives on CPU and
    GPU backends.
    """
    if matrix.ndim != 2 or matrix.n_batch != 0 or matrix.n_dense != 0:
        raise ValueError("matrix must be an unbatched rank-two BCOO array.")
    if dense.ndim != 2 or dense.shape[0] != matrix.shape[1]:
        raise ValueError(
            "dense must have shape (matrix.shape[1], number_of_columns)."
        )
    rows = matrix.indices[:, 0]
    columns = matrix.indices[:, 1]
    products = matrix.data[:, jnp.newaxis] * dense[columns, :]
    return jnp.zeros(
        (matrix.shape[0], dense.shape[1]), dtype=products.dtype
    ).at[rows, :].add(products)


def sparse_expm_action(
    generator: jsparse.BCOO,
    amplitude: jnp.ndarray,
    states: jnp.ndarray,
    *,
    taylor_order: int = 24,
    scaling_steps: int = 8,
) -> jnp.ndarray:
    """Differentiably evaluate ``exp(amplitude*generator) @ states``.

    A scaled Taylor action uses only sparse matrix--dense matrix products.  It
    never constructs the exponential or converts the generator to a dense
    matrix.  The static loop bounds keep reverse-mode JAX differentiation
    available during all local and global ADAPT optimizations.
    """
    if states.ndim != 2:
        raise ValueError(
            f"states must have shape (dimension, rank), got {states.shape}."
        )
    if taylor_order < 2 or scaling_steps < 1:
        raise ValueError("Invalid matrix-free exponential controls.")
    scaled_amplitude = amplitude / float(scaling_steps)

    def one_step(current):
        def taylor_term(order, carry):
            term, accumulated = carry
            next_term = (scaled_amplitude / order) * _portable_bcoo_matmat(
                generator, term
            )
            return next_term, accumulated + next_term

        _, accumulated = jax.lax.fori_loop(
            1,
            taylor_order + 1,
            taylor_term,
            (current, current),
        )
        return accumulated

    return jax.lax.fori_loop(
        0, scaling_steps, lambda _, current: one_step(current), states
    )


def apply_gate_to_state_ensemble_matrix_free(
    states: jnp.ndarray,
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    eps: float = 1e-15,
    subspace_indices: tuple[int, ...] | None = None,
) -> jnp.ndarray:
    """Apply a Bose--Hubbard gate without a dense global unitary."""
    diagonal = _matrix_free_diagonal(
        gate, params, cutoff, num_sites, subspace_indices
    )
    if diagonal is not None:
        new_states = jnp.exp(1j * diagonal)[:, jnp.newaxis] * states
    elif gate.name in {"BS", "BSY", "BSX"} and subspace_indices is not None:
        # In a complete fixed-particle sector the local beam splitter can be
        # constructed exactly by the stable Fock-space recurrence and then
        # embedded as a sparse sector operator.  This avoids differentiating
        # the much larger sparse Taylor/fori_loop program once per circuit
        # gate, which can exhaust LLVM code-section space for long circuits.
        # The global d x d unitary is never materialized.
        if gate.name == "BS":
            amplitude, phase = params[0], params[1]
        elif gate.name == "BSY":
            amplitude, phase = params[0], jnp.asarray(0.0)
        else:
            amplitude, phase = params[0], jnp.asarray(0.5 * jnp.pi)
        amplitude = jnp.arctan2(jnp.sin(amplitude), jnp.cos(amplitude))
        local_u = gates_opt.beamsplitter(amplitude, phase, cutoff)
        sector_u = embed_gate_in_subspace(
            local_u,
            cutoff,
            num_sites,
            gate.modes,
            tuple(int(index) for index in subspace_indices),
        )
        new_states = (
            _portable_bcoo_matmat(sector_u, states)
            if isinstance(sector_u, jsparse.BCOO)
            else sector_u @ states
        )
    else:
        generator, amplitude = sparse_gate_generator(
            gate,
            params,
            cutoff,
            num_sites,
            subspace_indices=subspace_indices,
        )
        if gate.name in {"BS", "BSY", "BSX"}:
            # Bosonic beam splitters are exactly 2*pi periodic. Keeping the
            # equivalent principal angle bounds the exponential-action error
            # when an unconstrained BFGS step proposes a very large value.
            amplitude = jnp.arctan2(jnp.sin(amplitude), jnp.cos(amplitude))
            scaling_steps = 8
        else:
            scaling_steps = 32
        new_states = sparse_expm_action(
            generator,
            amplitude,
            states,
            scaling_steps=scaling_steps,
        )
    norms = jnp.linalg.norm(new_states, axis=0)
    return new_states / jnp.where(norms > eps, norms, 1.0)[jnp.newaxis, :]


def normalize_density(rho: jnp.ndarray, eps: float = 1e-15) -> jnp.ndarray:
    """Hermitize and trace-normalize after finite-cutoff gate application."""
    rho = 0.5 * (rho + jnp.conj(rho.T))
    tr = jnp.real(jnp.trace(rho))
    return rho / jnp.where(jnp.abs(tr) > eps, tr, 1.0)


def apply_gate_to_density(
    rho: jnp.ndarray,
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
) -> jnp.ndarray:
    full_u = embedded_gate_matrix(
        gate,
        params,
        cutoff,
        num_sites,
        subspace_indices=subspace_indices,
        global_gate_builders=global_gate_builders,
    )
    return normalize_density(full_u @ rho @ jnp.conj(full_u.T))


def apply_gate_to_state(
    state: jnp.ndarray,
    gate: GateSpec,
    params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    eps: float = 1e-15,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
    evolution_mode: str = "materialized",
) -> jnp.ndarray:
    """Apply an embedded gate to a pure state and safely normalize it."""
    if evolution_mode == "matrix_free":
        return apply_gate_to_state_ensemble_matrix_free(
            state[:, jnp.newaxis],
            gate,
            params,
            cutoff,
            num_sites,
            eps=eps,
            subspace_indices=subspace_indices,
        )[:, 0]
    if evolution_mode != "materialized":
        raise ValueError("evolution_mode must be 'materialized' or 'matrix_free'.")
    full_u = embedded_gate_matrix(
        gate,
        params,
        cutoff,
        num_sites,
        subspace_indices=subspace_indices,
        global_gate_builders=global_gate_builders,
    )
    new_state = full_u @ state
    norm = jnp.linalg.norm(new_state)
    return new_state / jnp.where(norm > eps, norm, 1.0)


def apply_circuit_to_state(
    state0: jnp.ndarray,
    selected_gates: Sequence[GateSpec],
    theta_params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
    evolution_mode: str = "materialized",
) -> jnp.ndarray:
    """Apply a selected ADAPT circuit to a pure state vector."""
    state = state0
    pos = 0

    for gate in selected_gates:
        gate_params = theta_params[pos : pos + gate.num_params]
        state = apply_gate_to_state(
            state=state,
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
        raise ValueError(
            f"Unused theta parameters: consumed {pos}, got {theta_params.shape[0]}."
        )

    return state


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
        raise ValueError(
            f"states must have shape (dimension, rank), got {states.shape}."
        )
    if evolution_mode == "matrix_free":
        if global_gate_builders and gate.name in global_gate_builders:
            raise ValueError(
                f"Global gate {gate.name} has no sparse matrix-free generator."
            )
        return apply_gate_to_state_ensemble_matrix_free(
            states,
            gate,
            params,
            cutoff,
            num_sites,
            eps=eps,
            subspace_indices=subspace_indices,
        )
    if evolution_mode != "materialized":
        raise ValueError("evolution_mode must be 'materialized' or 'matrix_free'.")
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
        raise ValueError(
            f"Unused theta parameters: consumed {pos}, got {theta_params.shape[0]}."
        )
    return states


def apply_circuit_to_density(
    rho0: jnp.ndarray,
    selected_gates: Sequence[GateSpec],
    theta_params: jnp.ndarray,
    cutoff: int,
    num_sites: int,
    subspace_indices: tuple[int, ...] | None = None,
    global_gate_builders: Mapping[str, GlobalGateBuilder] | None = None,
) -> jnp.ndarray:
    rho = rho0
    pos = 0

    for gate in selected_gates:
        gate_params = theta_params[pos : pos + gate.num_params]
        rho = apply_gate_to_density(
            rho=rho,
            gate=gate,
            params=gate_params,
            cutoff=cutoff,
            num_sites=num_sites,
            subspace_indices=subspace_indices,
            global_gate_builders=global_gate_builders,
        )
        pos += gate.num_params

    if pos != theta_params.shape[0]:
        raise ValueError(
            f"Unused theta parameters: consumed {pos}, got {theta_params.shape[0]}."
        )

    return rho
