"""Physics-informed shared initialization circuits for BKC models.

The optional circuit implemented here has the form

    U_seed = U_corr V_Kerr U_F^dagger U_sq U_R U_F.

``U_F`` is a Fourier interferometer compiled into phase rotations and
hard-wall-unitary beam splitters.  ``U_sq`` is the analytic Bogoliubov
squeezing layer of the stable translationally invariant quadratic BKC.
``V_Kerr`` and ``U_corr`` are small variational warm-up layers.  Every gate is
global-parity preserving and the same circuit is applied to every retained
TEPID reference state.

The returned parameters are initial values only.  The analytic Bogoliubov
prefix is identified explicitly so production drivers can cache and freeze it
during routine ADAPT growth, while leaving the Kerr/correlation warm-up and
later ADAPT angles variational.  A final joint optimization may unfreeze the
complete circuit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


BKC_INITIAL_CIRCUIT_NONE = "none"
BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR = "bogoliubov_kerr"
BKC_INITIAL_CIRCUIT_RESCUE_BLOCK = "rescue_block"


def bkc_interaction_continuation_schedule(
    target_interaction: float,
) -> tuple[float, ...]:
    """Return the production continuation path from the quadratic model.

    The two manuscript profiles use explicit steps chosen to avoid exposing
    the quadratic Bogoliubov seed to the complete Kerr landscape at once.
    Other targets receive an evenly spaced path with increments no larger
    than 0.25 in magnitude.
    """
    target = float(target_interaction)
    if np.isclose(target, 0.0):
        return (0.0,)
    if np.isclose(target, -0.2):
        return (0.0, -0.1, -0.2)
    if np.isclose(target, -1.0):
        return (0.0, -0.25, -0.5, -0.75, -1.0)
    steps = max(1, int(np.ceil(abs(target) / 0.25)))
    return tuple(float(value) for value in np.linspace(0.0, target, steps + 1))


def canonical_bkc_initial_circuit(name: str | None) -> str:
    """Normalize public names for the selectable BKC seed circuit."""
    key = "none" if name is None else str(name).strip().lower().replace("-", "_")
    aliases = {
        "off": BKC_INITIAL_CIRCUIT_NONE,
        "bare_fock": BKC_INITIAL_CIRCUIT_NONE,
        "bogoliubov": BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR,
        "bogoliubov_kerr": BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR,
        "bkc_informed": BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR,
        "rescue": BKC_INITIAL_CIRCUIT_RESCUE_BLOCK,
        "rescue_block": BKC_INITIAL_CIRCUIT_RESCUE_BLOCK,
    }
    canonical = aliases.get(key, key)
    if canonical not in {
        BKC_INITIAL_CIRCUIT_NONE,
        BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR,
        BKC_INITIAL_CIRCUIT_RESCUE_BLOCK,
    }:
        raise ValueError(
            "BKC initial circuit must be 'none', 'bogoliubov_kerr', "
            "or 'rescue_block'."
        )
    return canonical


@dataclass(frozen=True)
class BKCInitialCircuit:
    """A gate-level BKC warm start and its scientific decomposition."""

    name: str
    gates: tuple[tuple[str, list[int], int], ...]
    theta_params: tuple[float, ...]
    component_gate_counts: dict[str, int]
    momenta: tuple[float, ...]
    xi: tuple[float, ...]
    pairing_modes: tuple[float, ...]
    squeezing_parameters: tuple[float, ...]

    @property
    def num_gates(self) -> int:
        return len(self.gates)

    @property
    def num_parameters(self) -> int:
        return len(self.theta_params)

    @property
    def bogoliubov_gate_count(self) -> int:
        """Number of native gates in ``U_F^dagger U_sq U_R U_F``."""
        return sum(
            int(self.component_gate_counts.get(component, 0))
            for component in ("U_F", "U_R", "U_sq", "U_F_dagger")
        )

    @property
    def bogoliubov_parameter_count(self) -> int:
        """Number of leading parameters belonging to the analytic prefix."""
        return sum(
            int(gate[2]) for gate in self.gates[: self.bogoliubov_gate_count]
        )

    def to_metadata(self) -> dict:
        return {
            "name": self.name,
            "num_gates": self.num_gates,
            "num_parameters": self.num_parameters,
            "component_gate_counts": dict(self.component_gate_counts),
            "momenta": list(self.momenta),
            "xi": list(self.xi),
            "pairing_modes": list(self.pairing_modes),
            "squeezing_parameters": list(self.squeezing_parameters),
            "shared_across_retained_states": True,
            "bogoliubov_gate_count": self.bogoliubov_gate_count,
            "bogoliubov_parameter_count": self.bogoliubov_parameter_count,
            "bogoliubov_prefix_cached": self.bogoliubov_gate_count > 0,
            "bogoliubov_prefix_frozen_during_adapt": True,
            "jointly_reoptimized_at_final_pass": True,
            "gate_count_convention": "native_initialization_gates_included",
        }


def _beam_splitter_matrix(
    num_modes: int,
    first: int,
    second: int,
    theta: float,
    phase: float,
) -> np.ndarray:
    """Single-particle matrix matching ``BSU(theta, phase)``."""
    matrix = np.eye(num_modes, dtype=np.complex128)
    cosine = np.cos(theta)
    sine = np.sin(theta)
    matrix[first, first] = cosine
    matrix[first, second] = sine * np.exp(1j * phase)
    matrix[second, first] = -sine * np.exp(-1j * phase)
    matrix[second, second] = cosine
    return matrix


def fourier_matrix(num_modes: int) -> np.ndarray:
    """Return the unitary site-to-momentum discrete Fourier matrix."""
    if num_modes < 1:
        raise ValueError("num_modes must be positive.")
    indices = np.arange(num_modes, dtype=float)
    return np.exp(
        -2j * np.pi * np.outer(indices, indices) / float(num_modes)
    ) / np.sqrt(float(num_modes))


def _unitary_interferometer_gates(
    unitary: np.ndarray,
) -> tuple[list[tuple[str, list[int], int]], list[float]]:
    """Compile a passive unitary into R and BSU gates by complex Givens QR.

    Gate order follows the repository convention: entries are applied from
    left to right to a state, so the last listed matrix is the leftmost factor
    in the total single-particle transformation.
    """
    target = np.asarray(unitary, dtype=np.complex128)
    if target.ndim != 2 or target.shape[0] != target.shape[1]:
        raise ValueError("unitary must be a square matrix.")
    num_modes = int(target.shape[0])
    if not np.allclose(
        target.conj().T @ target,
        np.eye(num_modes),
        rtol=0.0,
        atol=5e-13,
    ):
        raise ValueError("The requested interferometer is not unitary.")

    triangular = target.copy()
    eliminations: list[tuple[int, int, float, float]] = []
    for column in range(num_modes - 1):
        for row in range(num_modes - 1, column, -1):
            first = row - 1
            second = row
            upper = triangular[first, column]
            lower = triangular[second, column]
            if abs(lower) < 1e-14:
                continue
            theta = float(np.arctan2(abs(lower), abs(upper)))
            if abs(upper) < 1e-14:
                phase = float(-np.angle(lower))
            else:
                phase = float(np.angle(upper) - np.angle(lower))
            givens = _beam_splitter_matrix(
                num_modes, first, second, theta, phase
            )
            triangular = givens @ triangular
            eliminations.append((first, second, theta, phase))

    off_diagonal = triangular - np.diag(np.diag(triangular))
    if np.max(np.abs(off_diagonal), initial=0.0) > 5e-12:
        raise RuntimeError("Complex Givens decomposition did not diagonalize U.")

    gates: list[tuple[str, list[int], int]] = []
    parameters: list[float] = []
    for mode, diagonal in enumerate(np.diag(triangular)):
        phase = float(np.angle(diagonal))
        if abs(phase) > 1e-14:
            gates.append(("R", [mode], 1))
            parameters.append(phase)
    for first, second, theta, phase in reversed(eliminations):
        gates.append(("BSU", [first, second], 2))
        parameters.extend((-theta, phase))
    return gates, parameters


def fourier_interferometer_gates(
    num_modes: int,
    *,
    inverse: bool = False,
) -> tuple[list[tuple[str, list[int], int]], list[float]]:
    """Return a native decomposition of ``U_F`` or ``U_F^dagger``."""
    target = fourier_matrix(num_modes)
    if inverse:
        target = target.conj().T
    return _unitary_interferometer_gates(target)


def interferometer_single_particle_matrix(
    gates: Sequence[tuple[str, Sequence[int], int]],
    theta_params: Sequence[float],
    num_modes: int,
) -> np.ndarray:
    """Reconstruct the single-particle matrix of an R/BSU circuit."""
    total = np.eye(num_modes, dtype=np.complex128)
    position = 0
    for name, modes, num_params in gates:
        if name == "R":
            local = np.eye(num_modes, dtype=np.complex128)
            local[int(modes[0]), int(modes[0])] = np.exp(
                1j * float(theta_params[position])
            )
        elif name == "BSU":
            local = _beam_splitter_matrix(
                num_modes,
                int(modes[0]),
                int(modes[1]),
                float(theta_params[position]),
                float(theta_params[position + 1]),
            )
        else:
            raise ValueError(f"Unsupported interferometer gate {name!r}.")
        total = local @ total
        position += int(num_params)
    if position != len(theta_params):
        raise ValueError("Interferometer parameter count does not match its gates.")
    return total


def _append_component(
    all_gates: list[tuple[str, list[int], int]],
    all_parameters: list[float],
    counts: dict[str, int],
    component: str,
    gates: Sequence[tuple[str, Sequence[int], int]],
    parameters: Sequence[float],
) -> None:
    all_gates.extend(
        (str(name), [int(mode) for mode in modes], int(num_params))
        for name, modes, num_params in gates
    )
    all_parameters.extend(float(value) for value in parameters)
    counts[component] = counts.get(component, 0) + len(gates)


def bkc_bogoliubov_kerr_initial_circuit(
    *,
    num_sites: int,
    hopping: float,
    pairing: float,
    chemical_potential: float,
    kerr_interaction: float,
    periodic: bool,
    kerr_initial_angle: float = 0.05,
    correction_scale: float = 0.02,
) -> BKCInitialCircuit:
    """Build ``U_corr V_Kerr U_F^dagger U_sq U_R U_F``.

    The analytic Bogoliubov layer currently requires a real, translationally
    invariant periodic chain.  Self-conjugate momenta use ``SU`` and each
    distinct ``(k,-k)`` pair uses one ``S2U``.  Signed squeeze parameters are
    represented by a nonnegative magnitude and a phase of zero or pi.
    """
    if num_sites < 1:
        raise ValueError("num_sites must be positive.")
    if not periodic:
        raise ValueError(
            "The analytic Fourier-Bogoliubov seed currently requires PBC."
        )
    if hopping <= 0.0:
        raise ValueError("hopping must be positive.")
    if kerr_initial_angle < 0.0 or correction_scale < 0.0:
        raise ValueError("Warm-start amplitudes must be nonnegative.")

    momenta = 2.0 * np.pi * np.arange(num_sites, dtype=float) / num_sites
    xi = -2.0 * float(hopping) * np.cos(momenta) - float(chemical_potential)
    pairing_modes = 2.0 * float(pairing) * np.cos(momenta)
    if np.any(xi <= np.abs(pairing_modes)):
        raise ValueError(
            "The analytic Bogoliubov seed requires xi_k > |Delta_k| for "
            "every momentum. Use the bare-Fock initialization outside the "
            "stable quadratic region."
        )
    signed_squeezing = -0.5 * np.arctanh(pairing_modes / xi)

    gates: list[tuple[str, list[int], int]] = []
    parameters: list[float] = []
    counts: dict[str, int] = {}

    fourier_gates, fourier_parameters = fourier_interferometer_gates(num_sites)
    _append_component(
        gates, parameters, counts, "U_F", fourier_gates, fourier_parameters
    )

    # For the real time-reversal-symmetric Hamiltonians used in this project,
    # the Fourier-space pairing coefficients are real.  U_R is therefore the
    # identity at the analytic starting point.  Keeping the rotations in the
    # warm-up architecture makes their phases variational during joint
    # reoptimization and extends directly to phase-aligned complex pairings.
    rotation_gates = [("R", [mode], 1) for mode in range(num_sites)]
    rotation_parameters = [0.0] * num_sites
    _append_component(
        gates, parameters, counts, "U_R", rotation_gates, rotation_parameters
    )

    squeezing_gates: list[tuple[str, list[int], int]] = []
    squeezing_parameters: list[float] = []
    visited: set[int] = set()
    for momentum_index in range(num_sites):
        if momentum_index in visited:
            continue
        partner = (-momentum_index) % num_sites
        signed = float(signed_squeezing[momentum_index])
        magnitude = abs(signed)
        phase = 0.0 if signed >= 0.0 else float(np.pi)
        if partner == momentum_index:
            squeezing_gates.append(("SU", [momentum_index], 2))
        else:
            squeezing_gates.append(("S2U", [momentum_index, partner], 2))
            if not np.isclose(
                signed,
                float(signed_squeezing[partner]),
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError("k and -k require matching squeeze parameters.")
        squeezing_parameters.extend((magnitude, phase))
        visited.add(momentum_index)
        visited.add(partner)
    _append_component(
        gates,
        parameters,
        counts,
        "U_sq",
        squeezing_gates,
        squeezing_parameters,
    )

    inverse_gates, inverse_parameters = fourier_interferometer_gates(
        num_sites, inverse=True
    )
    _append_component(
        gates,
        parameters,
        counts,
        "U_F_dagger",
        inverse_gates,
        inverse_parameters,
    )

    if not np.isclose(kerr_interaction, 0.0) and kerr_initial_angle > 0.0:
        kerr_gates = [("K", [mode], 1) for mode in range(num_sites)]
        # The Hamiltonian convention is -U n(n-1)/2.  A common positive seed
        # magnitude is deliberately independent of the sign of U; subsequent
        # physical-free-energy optimization determines the useful phases.
        kerr_parameters = [float(kerr_initial_angle)] * num_sites
        _append_component(
            gates,
            parameters,
            counts,
            "V_Kerr",
            kerr_gates,
            kerr_parameters,
        )
    else:
        counts["V_Kerr"] = 0

    if correction_scale > 0.0:
        pairs = [
            (site, (site + 1) % num_sites) for site in range(num_sites)
        ]
        # For two sites the periodic closing bond duplicates the first bond.
        pairs = list(dict.fromkeys(tuple(sorted(pair)) for pair in pairs))
        correction_gates: list[tuple[str, list[int], int]] = []
        correction_parameters: list[float] = []
        for first, second in pairs:
            correction_gates.append(("S2U", [first, second], 2))
            correction_parameters.extend((float(correction_scale), 0.0))
        for first, second in pairs:
            correction_gates.append(("BSU", [first, second], 2))
            correction_parameters.extend((float(correction_scale), 0.0))
        for mode in range(num_sites):
            correction_gates.append(("R", [mode], 1))
            correction_parameters.append(float(correction_scale))
        _append_component(
            gates,
            parameters,
            counts,
            "U_corr",
            correction_gates,
            correction_parameters,
        )
    else:
        counts["U_corr"] = 0

    expected_parameters = sum(int(gate[2]) for gate in gates)
    if expected_parameters != len(parameters):
        raise RuntimeError("BKC initial circuit parameter accounting failed.")
    return BKCInitialCircuit(
        name=BKC_INITIAL_CIRCUIT_BOGOLIUBOV_KERR,
        gates=tuple(gates),
        theta_params=tuple(parameters),
        component_gate_counts=counts,
        momenta=tuple(float(value) for value in momenta),
        xi=tuple(float(value) for value in xi),
        pairing_modes=tuple(float(value) for value in pairing_modes),
        squeezing_parameters=tuple(float(value) for value in signed_squeezing),
    )


def bkc_rescue_block_initial_circuit(
    *,
    num_sites: int,
    periodic: bool,
    kerr_initial_angle: float = 0.05,
    correction_scale: float = 0.02,
) -> BKCInitialCircuit:
    """Use the fixed BKC Gaussian-Kerr rescue layer as a shared seed.

    This matches the gate order of the BKC tournament's structured rescue:
    one S2U and BSU on each bond, then one K and R on each site.  The
    Gaussian gates start slightly away from identity so Kerr gates act on
    superpositions rather than contributing only Fock-state phases.
    """
    if num_sites < 2:
        raise ValueError("The BKC rescue seed requires at least two sites.")
    if correction_scale < 0.0:
        raise ValueError("correction_scale must be nonnegative.")
    bonds = []
    bond_count = num_sites if periodic else num_sites - 1
    for site in range(bond_count):
        bond = tuple(sorted((site, (site + 1) % num_sites)))
        if bond not in bonds:
            bonds.append(bond)
    gates = (
        [("S2U", list(bond), 2) for bond in bonds]
        + [("BSU", list(bond), 2) for bond in bonds]
        + [("K", [site], 1) for site in range(num_sites)]
        + [("R", [site], 1) for site in range(num_sites)]
    )
    parameters = (
        [value for _ in bonds for value in (float(correction_scale), 0.0)]
        + [value for _ in bonds for value in (float(correction_scale), 0.0)]
        + [float(kerr_initial_angle)] * num_sites
        + [0.0] * num_sites
    )
    if len(parameters) != sum(gate[2] for gate in gates):
        raise RuntimeError("BKC rescue seed parameter accounting failed.")
    return BKCInitialCircuit(
        name=BKC_INITIAL_CIRCUIT_RESCUE_BLOCK,
        gates=tuple(gates),
        theta_params=tuple(parameters),
        component_gate_counts={
            "rescue_pair_squeezers": len(bonds),
            "rescue_beam_splitters": len(bonds),
            "rescue_local_kerr": num_sites,
            "rescue_rotations": num_sites,
        },
        momenta=(),
        xi=(),
        pairing_modes=(),
        squeezing_parameters=(),
    )


def make_bkc_initial_circuit(
    name: str | None,
    **model_parameters,
) -> BKCInitialCircuit | None:
    """Return the requested BKC initialization, or ``None`` for bare seeds."""
    canonical = canonical_bkc_initial_circuit(name)
    if canonical == BKC_INITIAL_CIRCUIT_NONE:
        return None
    if canonical == BKC_INITIAL_CIRCUIT_RESCUE_BLOCK:
        return bkc_rescue_block_initial_circuit(
            num_sites=int(model_parameters["num_sites"]),
            periodic=bool(model_parameters["periodic"]),
            kerr_initial_angle=float(
                model_parameters.get("kerr_initial_angle", 0.05)
            ),
            correction_scale=float(model_parameters.get("correction_scale", 0.02)),
        )
    return bkc_bogoliubov_kerr_initial_circuit(**model_parameters)
