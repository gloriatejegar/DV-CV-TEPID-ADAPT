"""Generate three TEPID-ADAPT paper-style plots for coupled harmonic oscillators.

Plots
-----
A. State-by-state infidelity and relative energy/free-energy errors at beta0.
B. Relative free-energy error versus beta, including fixed-unitary transfer for beta >= beta0.
C. Relative free-energy error versus oscillator coupling g at fixed beta0.

This version is self-contained with respect to the diagnostics: it does not
require extra fields such as ``state_infidelities`` to be present in
TEPIDResult.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter
from matplotlib.lines import Line2D
import numpy as np

from gate_pools import generate_gate_pool
from tepid_ho_ansatz import embed_gate, gate_matrix
from tepid_ho_hamiltonian import (
    coupled_ho_number_hamiltonian,
    exact_thermal_from_matrix,
)
from tepid_ho_optimization import (
    LATTICE_SCAN_RANK_ERROR_FLOOR,
    LATTICE_SCAN_RANK_ERROR_RATIO,
    LATTICE_SCAN_WEIGHT_MODE,
    TEPIDGenericAdaptOptimizer,
)

jax.config.update("jax_enable_x64", True)


# Paper-style typography using Matplotlib's built-in Computer Modern fonts.
# This does not require a system LaTeX installation.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,

        # Balanced paper-style typography. These sizes remain readable without
        # crowding the axes when the figures are inserted into a manuscript.
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 14,

        "axes.linewidth": 1.2,
        "lines.linewidth": 1.8,
        "lines.markersize": 7.0,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.dpi": 300,
    }
)


def format_log_axis(
    ax,
    axis: str = "y",
    *,
    lower: float | None = None,
    upper: float | None = None,
    label_every: int = 2,
) -> None:
    """Format a logarithmic axis without crowding its power-of-ten labels.

    Major labels are shown every ``label_every`` decades. For example, with
    limits 1e-16 to 1e-1 and label_every=2, the labels are approximately
    10^-1, 10^-3, ..., 10^-15. Unlabelled decades and 2--9 subdivisions are
    retained as minor ticks, so the logarithmic scale remains easy to read.
    """
    target = ax.yaxis if axis == "y" else ax.xaxis

    if lower is None or upper is None:
        lower, upper = ax.get_ylim() if axis == "y" else ax.get_xlim()

    positive_limits = [value for value in (lower, upper) if value > 0]
    if len(positive_limits) != 2:
        raise ValueError("Log-axis limits must both be positive.")

    low = min(positive_limits)
    high = max(positive_limits)
    min_exp = int(np.floor(np.log10(low)))
    max_exp = int(np.ceil(np.log10(high)))

    # Anchor the sequence at the largest visible exponent so Figure A displays
    # 10^-1, 10^-3, 10^-5, ... rather than 10^0, 10^-2, ...
    major_exponents = np.arange(max_exp, min_exp - 1, -label_every)
    major_ticks = 10.0 ** major_exponents

    target.set_major_locator(FixedLocator(major_ticks))
    target.set_major_formatter(LogFormatterMathtext(base=10.0))

    target.set_minor_locator(
        LogLocator(
            base=10.0,
            subs=np.arange(1, 10, dtype=float),
            numticks=200,
        )
    )
    target.set_minor_formatter(NullFormatter())


def csv_ints(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected a nonempty comma-separated integer list.")
    return values


def csv_floats(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Expected a nonempty comma-separated float list.")
    return values


def positive_for_log(values: Iterable[float], floor: float = 1e-16) -> np.ndarray:
    return np.maximum(np.asarray(list(values), dtype=float), floor)


def automatic_log_limits(
    values: Iterable[float],
    *,
    fallback: tuple[float, float] = (1e-16, 1e-1),
    margin_decades: float = 0.16,
) -> tuple[float, float]:
    """Return clean logarithmic limits with space around all markers.

    First, the data are enclosed by powers of ten immediately below and above
    the smallest and largest positive values. A small additional margin,
    measured in logarithmic decades, is then added on both sides. For example,
    ``margin_decades=0.16`` expands each boundary by a factor of about 1.45.

    This keeps markers away from the axes frame without wasting an entire
    additional decade of vertical space.
    """
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array) & (array > 0.0)]

    if array.size == 0:
        return fallback

    smallest = float(np.min(array))
    largest = float(np.max(array))

    lower_exp = int(np.floor(np.log10(smallest)))
    upper_exp = int(np.ceil(np.log10(largest)))

    lower_power = 10.0 ** lower_exp
    upper_power = 10.0 ** upper_exp

    # If a point lies exactly on a boundary power, move that power outward by
    # one decade before adding the smaller visual margin.
    if np.isclose(smallest, lower_power, rtol=1e-12, atol=0.0):
        lower_power /= 10.0
    if np.isclose(largest, upper_power, rtol=1e-12, atol=0.0):
        upper_power *= 10.0

    margin_factor = 10.0 ** float(margin_decades)
    lower = lower_power / margin_factor
    upper = upper_power * margin_factor

    if lower >= upper:
        lower /= 10.0
        upper *= 10.0

    return lower, upper


def relative_error(value: float, exact: float, floor: float = 1e-15) -> float:
    return abs(float(value) - float(exact)) / max(abs(float(exact)), floor)


def build_hamiltonian(args: argparse.Namespace, coupling: float):
    return coupled_ho_number_hamiltonian(
        cutoff=args.cutoff_N + 1,
        num_sites=args.num_sites,
        omega=args.omega,
        hbar=args.hbar,
        coupling=float(coupling),
        periodic=args.coupled_periodic,
    )


def run_optimizer(
    args: argparse.Namespace,
    *,
    beta: float,
    m: int,
    coupling: float,
    seed_offset: int = 0,
):
    H = build_hamiltonian(args, coupling)
    optimizer = TEPIDGenericAdaptOptimizer(
        cutoff_N=args.cutoff_N,
        beta=float(beta),
        hamiltonian=H,
        m=int(m),
        c_state_strategy=args.c_state_strategy,
        hbar=args.hbar,
        omega=args.omega,
        num_sites=args.num_sites,
        gate_pool=generate_gate_pool(args.num_sites, periodic=args.periodic_pool),
        periodic_pool=args.periodic_pool,
        adapt_iters=args.adapt_iters,
        grad_threshold=args.grad_thr,
        lookahead_top_k=getattr(args, "adapt_top_k", 5),
        candidate_maxiter=getattr(args, "candidate_maxiter", 500),
        bfgs_maxiter=args.bfgs_maxiter,
        bfgs_gtol=args.bfgs_gtol,
        seed=args.seed + int(seed_offset),
        exact_compare=True,
        weight_mode=LATTICE_SCAN_WEIGHT_MODE,
        rank_error_stop_ratio=LATTICE_SCAN_RANK_ERROR_RATIO,
        rank_error_stop_floor=LATTICE_SCAN_RANK_ERROR_FLOOR,
        progress_rescue=True,
        progress_rescue_min_fraction=0.01,
        equal_gate_count_rescue=True,
    )
    result = optimizer.run()
    return optimizer, result


def circuit_unitary(
    optimizer: TEPIDGenericAdaptOptimizer,
    theta_params: np.ndarray,
) -> np.ndarray:
    """Construct the optimized adaptive unitary in the full Hilbert space."""
    U = jnp.eye(optimizer.total_dim, dtype=jnp.complex128)
    pos = 0
    theta_j = jnp.asarray(theta_params, dtype=jnp.float64)

    for gate in optimizer.selected_gates:
        params = theta_j[pos : pos + gate.num_params]
        local_u = gate_matrix(gate, params, optimizer.cutoff)
        full_u = embed_gate(
            local_u,
            optimizer.cutoff,
            optimizer.num_sites,
            gate.modes,
        )
        # Gates are applied in selected_gates order: |psi> <- U_gate |psi>.
        U = full_u @ U
        pos += gate.num_params

    if pos != theta_j.size:
        raise ValueError(
            f"Circuit consumed {pos} theta parameters, but received {theta_j.size}."
        )
    return np.asarray(U, dtype=np.complex128)


def truncated_exact_free_energy(eigenvalues: np.ndarray, beta: float, m: int) -> float:
    vals = np.asarray(eigenvalues[:m], dtype=float)
    shift = float(np.min(vals))
    log_z = -beta * shift + np.log(np.sum(np.exp(-beta * (vals - shift))))
    return -log_z / beta


def fidelity_with_degenerate_subspace(
    state: np.ndarray,
    exact_evals: np.ndarray,
    exact_evecs: np.ndarray,
    target_energy: float,
    degeneracy_tol: float,
) -> float:
    """Project a prepared state onto the exact eigenspace at target_energy."""
    mask = np.isclose(exact_evals, target_energy, atol=degeneracy_tol, rtol=0.0)
    subspace = exact_evecs[:, mask]
    if subspace.shape[1] == 0:
        return 0.0
    overlaps = np.conj(subspace).T @ state
    return float(np.real(np.vdot(overlaps, overlaps)))



def density_matrix_from_spectral_data(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    beta: float,
    m: int | None = None,
) -> np.ndarray:
    """
    Construct an exact Gibbs density matrix from spectral data.

    If m is provided, only the lowest m eigenstates are retained and the
    Boltzmann probabilities are renormalized inside that truncated subspace.
    """
    evals = np.asarray(eigenvalues, dtype=float)
    evecs = np.asarray(eigenvectors, dtype=np.complex128)

    if m is not None:
        if m < 1 or m > evals.size:
            raise ValueError(f"m must satisfy 1 <= m <= {evals.size}. Got {m}.")
        evals = evals[:m]
        evecs = evecs[:, :m]

    shifted = evals - np.min(evals)
    weights = np.exp(-float(beta) * shifted)
    probabilities = weights / np.sum(weights)

    rho = (evecs * probabilities[None, :]) @ np.conj(evecs).T
    rho = 0.5 * (rho + np.conj(rho).T)
    return np.asarray(rho, dtype=np.complex128)


def project_to_density_matrix(matrix: np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """
    Hermitize, remove tiny negative numerical eigenvalues, and normalize trace.
    """
    rho = np.asarray(matrix, dtype=np.complex128)
    rho = 0.5 * (rho + np.conj(rho).T)

    evals, evecs = np.linalg.eigh(rho)
    evals = np.where(evals > tol, evals, 0.0)

    trace = float(np.sum(evals))
    if trace <= 0.0:
        raise ValueError("Density matrix has non-positive trace after projection.")

    evals = evals / trace
    rho = (evecs * evals[None, :]) @ np.conj(evecs).T
    return 0.5 * (rho + np.conj(rho).T)


def matrix_square_root_psd(matrix: np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """Principal square root of a Hermitian positive-semidefinite matrix."""
    hermitian = 0.5 * (
        np.asarray(matrix, dtype=np.complex128)
        + np.conj(np.asarray(matrix, dtype=np.complex128)).T
    )
    evals, evecs = np.linalg.eigh(hermitian)
    evals = np.where(evals > tol, evals, 0.0)
    return (evecs * np.sqrt(evals)[None, :]) @ np.conj(evecs).T


def uhlmann_fidelity(
    rho: np.ndarray,
    sigma: np.ndarray,
    tol: float = 1e-14,
) -> float:
    r"""
    Squared Uhlmann fidelity

        F(rho,sigma) = [Tr sqrt(sqrt(rho) sigma sqrt(rho))]^2.

    The result is clipped to [0,1] to remove roundoff excursions.
    """
    rho_psd = project_to_density_matrix(rho, tol=tol)
    sigma_psd = project_to_density_matrix(sigma, tol=tol)

    sqrt_rho = matrix_square_root_psd(rho_psd, tol=tol)
    middle = sqrt_rho @ sigma_psd @ sqrt_rho
    middle = 0.5 * (middle + np.conj(middle).T)

    middle_evals = np.linalg.eigvalsh(middle)
    middle_evals = np.where(middle_evals > tol, middle_evals, 0.0)

    fidelity = float(np.sum(np.sqrt(middle_evals)) ** 2)
    return float(np.clip(fidelity, 0.0, 1.0))

def add_diagnostics(
    args: argparse.Namespace,
    optimizer: TEPIDGenericAdaptOptimizer,
    result_dict: dict,
) -> dict:
    """Add all quantities required by the three plots."""
    H = np.asarray(optimizer.H, dtype=np.complex128)
    exact_evals, exact_evecs = np.linalg.eigh(H)
    theta = np.asarray(result_dict["theta_params"], dtype=float)
    U = circuit_unitary(optimizer, theta)

    prepared_rows = []
    for c_index in result_dict["c_indices"]:
        state = U[:, int(c_index)]
        norm = np.linalg.norm(state)
        if norm == 0:
            raise RuntimeError(f"Prepared state from basis index {c_index} has zero norm.")
        state = state / norm
        energy = float(np.real(np.vdot(state, H @ state)))
        prepared_rows.append((energy, int(c_index), state))

    # TEPID can permute the retained eigenstates. Sort by measured energy before
    # comparing with the ordered low-energy exact spectrum.
    prepared_rows.sort(key=lambda row: row[0])

    prepared_energies = [row[0] for row in prepared_rows]
    state_infidelities = []
    state_energy_relative_errors = []

    for k, (prepared_energy, _, state) in enumerate(prepared_rows):
        exact_energy = float(exact_evals[k])
        fidelity = fidelity_with_degenerate_subspace(
            state,
            exact_evals,
            exact_evecs,
            exact_energy,
            args.degeneracy_tol,
        )
        state_infidelities.append(max(0.0, 1.0 - min(1.0, fidelity)))
        state_energy_relative_errors.append(
            relative_error(prepared_energy, exact_energy)
        )

    beta = float(result_dict["beta"])
    m = int(result_dict["m"])
    exact_full = exact_thermal_from_matrix(optimizer.H, beta)
    exact_truncated_F = truncated_exact_free_energy(exact_evals, beta, m)

    # Optimized rank-m TEPID density matrix in the full Hilbert space.
    tepid_rho_m = np.asarray(
        optimizer.density_matrix(
            jnp.asarray(
                result_dict.get("weight_params", result_dict["logits"]),
                dtype=jnp.float64,
            ),
            jnp.asarray(result_dict["theta_params"], dtype=jnp.float64),
        ),
        dtype=np.complex128,
    )
    tepid_rho_m = project_to_density_matrix(
        tepid_rho_m,
        tol=args.fidelity_eig_tol,
    )

    # Exact rank-m Gibbs state and exact full Gibbs state.
    exact_rho_g_m = density_matrix_from_spectral_data(
        exact_evals,
        exact_evecs,
        beta,
        m=m,
    )
    exact_rho_g = density_matrix_from_spectral_data(
        exact_evals,
        exact_evecs,
        beta,
        m=None,
    )

    fidelity_rho_g_m = uhlmann_fidelity(
        tepid_rho_m,
        exact_rho_g_m,
        tol=args.fidelity_eig_tol,
    )
    fidelity_rho_g = uhlmann_fidelity(
        tepid_rho_m,
        exact_rho_g,
        tol=args.fidelity_eig_tol,
    )

    enriched = dict(result_dict)
    enriched.update(
        {
            "prepared_state_energies": prepared_energies,
            "exact_low_energy_eigenvalues": [
                float(x) for x in exact_evals[:m]
            ],
            "state_infidelities": state_infidelities,
            "state_energy_relative_errors": state_energy_relative_errors,
            "exact_truncated_free_energy": float(exact_truncated_F),
            "truncated_free_energy_relative_error": relative_error(
                result_dict["free_energy"], exact_truncated_F
            ),
            "relative_free_energy_error": relative_error(
                result_dict["free_energy"], exact_full["free_energy"]
            ),
            "truncated_gibbs_fidelity": float(fidelity_rho_g_m),
            "full_gibbs_fidelity": float(fidelity_rho_g),
            "truncated_gibbs_infidelity": max(
                0.0, 1.0 - float(fidelity_rho_g_m)
            ),
            "full_gibbs_infidelity": max(
                0.0, 1.0 - float(fidelity_rho_g)
            ),
        }
    )
    return enriched


def evaluate_fixed_unitary_at_beta(
    optimizer: TEPIDGenericAdaptOptimizer,
    prepared_state_energies: list[float],
    beta: float,
) -> dict:
    """Evaluate the beta0-trained basis-change unitary without reoptimizing it.

    The probabilities are changed to Boltzmann weights generated from the
    measured energies of the prepared states, while the adaptive unitary is
    held fixed.
    """
    energies = np.asarray(prepared_state_energies, dtype=float)
    shifted = energies - np.min(energies)
    weights = np.exp(-float(beta) * shifted)
    probabilities = weights / np.sum(weights)

    energy = float(np.dot(probabilities, energies))
    entropy = float(
        -np.sum(probabilities * np.log(np.clip(probabilities, 1e-300, 1.0)))
    )
    free_energy = energy - entropy / float(beta)

    exact = exact_thermal_from_matrix(optimizer.H, float(beta))
    return {
        "beta": float(beta),
        "energy": energy,
        "entropy": entropy,
        "free_energy": free_energy,
        "exact_free_energy": float(exact["free_energy"]),
        "relative_free_energy_error": relative_error(
            free_energy, exact["free_energy"]
        ),
        "mu": [float(x) for x in probabilities],
    }


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def plot_state_accuracy(args, beta0_results: dict[int, dict], output: Path) -> None:
    """
    Plot every available infidelity and relative-error point explicitly.

    Each rank m has:
      * m circle points for state infidelities;
      * m triangle points for eigenenergy relative errors;
      * one circle and one triangle at rho_G^(m);
      * one circle and one triangle at rho_G.

    Circles and triangles are intentionally separated horizontally, and the
    different m-series receive wider offsets, so no point is hidden underneath
    another point.
    """
    fig, ax_left = plt.subplots(figsize=(10.8, 6.6), constrained_layout=False)
    ax_right = ax_left.twinx()

    m_values = sorted(beta0_results)
    m_max = max(m_values)

    # Nominal category centers.
    state_centers = np.arange(m_max, dtype=float)
    rho_trunc_center = float(m_max)
    rho_full_center = float(m_max + 1)
    category_centers = np.arange(m_max + 2, dtype=float)

    x_labels = [str(k) for k in range(m_max)] + [
        r"$\rho_G^{(m)}$",
        r"$\rho_G$",
    ]

    # Determine a shared logarithmic range from every circle and triangle in
    # Figure A. The limits are clean powers of ten just outside the data range.
    figure_a_values: list[float] = []
    for result in beta0_results.values():
        figure_a_values.extend(result["state_infidelities"])
        figure_a_values.extend(result["state_energy_relative_errors"])
        figure_a_values.extend(
            [
                result["truncated_gibbs_infidelity"],
                result["full_gibbs_infidelity"],
                result["truncated_free_energy_relative_error"],
                result["relative_free_energy_error"],
            ]
        )

    # Match the numerical plotting floor used by positive_for_log().
    figure_a_values = positive_for_log(figure_a_values, floor=1e-16)
    figure_a_ymin, figure_a_ymax = automatic_log_limits(figure_a_values)

    # Wide series offsets ensure m=3,6,10 do not overlap.
    if len(m_values) == 1:
        series_offsets = np.array([0.0])
    else:
        series_offsets = np.linspace(-0.28, 0.28, len(m_values))

    # Within each m-series, move circles left and triangles right.
    circle_shift = -0.055
    triangle_shift = +0.055

    for series_offset, m in zip(series_offsets, m_values):
        result = beta0_results[m]

        infid = positive_for_log(result["state_infidelities"])
        energy_err = positive_for_log(result["state_energy_relative_errors"])

        if len(infid) != m:
            raise ValueError(
                f"m={m}: expected {m} state infidelities, got {len(infid)}."
            )
        if len(energy_err) != m:
            raise ValueError(
                f"m={m}: expected {m} state-energy errors, got {len(energy_err)}."
            )

        state_indices = np.arange(m, dtype=float)

        circle_x = state_indices + series_offset + circle_shift
        triangle_x = state_indices + series_offset + triangle_shift

        # Plot circles first and obtain their color.
        circle_artist = ax_left.scatter(
            circle_x,
            infid,
            marker="o",
            s=76,
            linewidths=0.8,
            edgecolors="black",
            zorder=5,
            label="_nolegend_",
        )
        color = circle_artist.get_facecolor()[0]

        # Plot every eigenenergy-error triangle with a distinct x position.
        ax_right.scatter(
            triangle_x,
            energy_err,
            marker="^",
            s=96,
            linewidths=1.0,
            edgecolors="black",
            facecolors=[color],
            zorder=10,
            label="_nolegend_",
        )

        # Plot Gibbs-state infidelities (circles) for both the exact truncated
        # Gibbs state rho_G^(m) and the exact full Gibbs state rho_G.
        gibbs_circle_x = np.array(
            [rho_trunc_center, rho_full_center], dtype=float
        ) + series_offset + circle_shift
        gibbs_infid = positive_for_log(
            [
                result["truncated_gibbs_infidelity"],
                result["full_gibbs_infidelity"],
            ]
        )
        ax_left.scatter(
            gibbs_circle_x,
            gibbs_infid,
            marker="o",
            s=84,
            linewidths=0.9,
            edgecolors="black",
            facecolors=[color],
            zorder=7,
        )

        # Plot both Gibbs free-energy relative errors (triangles) for every m.
        gibbs_triangle_x = np.array(
            [rho_trunc_center, rho_full_center], dtype=float
        ) + series_offset + triangle_shift
        gibbs_err = positive_for_log(
            [
                result["truncated_free_energy_relative_error"],
                result["relative_free_energy_error"],
            ]
        )

        ax_right.scatter(
            gibbs_triangle_x,
            gibbs_err,
            marker="^",
            s=104,
            linewidths=1.1,
            edgecolors="black",
            facecolors=[color],
            zorder=11,
        )

        # Optional thin guide lines make coincident machine-precision points
        # easier to count without implying interpolation between categories.
        ax_left.plot(
            circle_x,
            infid,
            linestyle="none",
            marker="",
            color=color,
            alpha=0.0,
        )

    ax_left.set_yscale("log")
    ax_right.set_yscale("log")

    ax_left.set_xlabel("State index")
    ax_left.set_ylabel(r"$1-\mathcal{F}\; (\bigcirc)$")
    ax_right.set_ylabel(r"Relative error $\;(\triangle)$")

    ax_left.set_xticks(category_centers)
    ax_left.set_xticklabels(x_labels, rotation=0, ha="center")
    ax_left.set_xlim(-0.70, m_max + 1.90)
    ax_left.tick_params(axis="x", pad=8)
    ax_left.tick_params(axis="y", pad=5)
    ax_right.tick_params(axis="y", pad=5)

    # Use fixed paper-style logarithmic ranges instead of tightly auto-cropping
    # around machine-precision values. This keeps the left axis readable and
    # shows the full accuracy scale even when all infidelities are ~1e-16.
    ax_left.set_ylim(figure_a_ymin, figure_a_ymax)
    ax_right.set_ylim(figure_a_ymin, figure_a_ymax)
    format_log_axis(
        ax_left,
        lower=figure_a_ymin,
        upper=figure_a_ymax,
        label_every=2,
    )
    format_log_axis(
        ax_right,
        lower=figure_a_ymin,
        upper=figure_a_ymax,
        label_every=2,
    )
    ax_left.tick_params(axis="both", which="major", length=5.5, width=1.1)
    ax_left.tick_params(axis="both", which="minor", length=3.0, width=0.8)
    ax_right.tick_params(axis="y", which="major", length=5.5, width=1.1)
    ax_right.tick_params(axis="y", which="minor", length=3.0, width=0.8)

    ax_left.grid(True, which="major", alpha=0.30, linewidth=0.8)
    ax_left.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    # ax_left.set_title(
    #     fr"State and Gibbs-state accuracy at $\beta_0={args.beta0:g}$, "
    #     fr"$g={args.coupling:g}$"
    # )

    # Paper-style legend: marker meaning is shown in the y-axis labels,
    # while the legend only maps color to the retained rank m.
    color_handles = []
    color_labels = []

    for series_offset, m in zip(series_offsets, m_values):
        # Reuse the same Matplotlib default color sequence used by the plotted
        # circle series. tab10 is Matplotlib's default qualitative palette.
        color = plt.get_cmap("tab10")(m_values.index(m) % 10)
        color_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="None",
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=8,
            )
        )
        color_labels.append(fr"$m={m}$")

    ax_left.legend(
        handles=color_handles,
        labels=color_labels,
        fontsize=14,
        loc="upper left",
        frameon=True,
        borderpad=0.8,
        labelspacing=0.8,
        handletextpad=0.8,
    )

    # Explicit margins prevent the dual y-axis labels and the final
    # rho labels from being clipped, while leaving enough plotting area.
    fig.subplots_adjust(left=0.14, right=0.86, bottom=0.23, top=0.97)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

def plot_beta_transfer(args, beta_payload: dict[int, dict], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.8), constrained_layout=False)

    for m, data in sorted(beta_payload.items()):
        vqa_beta = np.asarray(data["vqa_beta"], dtype=float)
        vqa_err = positive_for_log(data["vqa_relative_error"])
        transfer_beta = np.asarray(data["transfer_beta"], dtype=float)
        transfer_err = positive_for_log(data["transfer_relative_error"])

        line, = ax.plot(
            vqa_beta,
            vqa_err,
            marker="o",
            label=fr"$m={m}$ VQA",
        )
        if transfer_beta.size:
            ax.plot(
                transfer_beta,
                transfer_err,
                linestyle="--",
                color=line.get_color(),
                label=fr"$m={m}$ fixed $V_A$",
            )

    ax.axvline(
        args.beta0,
        color="grey",
        linestyle=":",
        linewidth=1.2,
        label=fr"$\beta_0={args.beta0:g}$",
    )
    ax.set_yscale("log")

    beta_plot_values: list[float] = []
    for data in beta_payload.values():
        beta_plot_values.extend(data["vqa_relative_error"])
        beta_plot_values.extend(data["transfer_relative_error"])
    beta_plot_values = positive_for_log(beta_plot_values, floor=1e-16)
    ymin, ymax = automatic_log_limits(beta_plot_values)
    ax.set_ylim(ymin, ymax)
    format_log_axis(ax, lower=ymin, upper=ymax, label_every=2)
    ax.tick_params(axis="both", which="major", length=5.5, width=1.1)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.8)
    ax.set_xlabel(r"Inverse temperature $\beta$")
    ax.set_ylabel("Relative error")
    # ax.set_title(fr"Temperature transfer at coupling $g={args.coupling:g}$")
    ax.grid(True, which="major", alpha=0.30, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax.legend(fontsize=11, ncol=2, loc="upper right", frameon=True, columnspacing=1.0)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.97)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_coupling_scan(args, coupling_payload: dict[int, dict], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 5.6), constrained_layout=False)

    for m, data in sorted(coupling_payload.items()):
        ax.plot(
            data["coupling"],
            positive_for_log(data["relative_free_energy_error"]),
            marker="o",
            label=fr"$m={m}$",
        )

    ax.set_yscale("log")

    coupling_plot_values: list[float] = []
    for data in coupling_payload.values():
        coupling_plot_values.extend(data["relative_free_energy_error"])
    coupling_plot_values = positive_for_log(coupling_plot_values, floor=1e-16)
    ymin, ymax = automatic_log_limits(coupling_plot_values)
    ax.set_ylim(ymin, ymax)
    format_log_axis(ax, lower=ymin, upper=ymax, label_every=2)
    ax.tick_params(axis="both", which="major", length=5.5, width=1.1)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.8)
    ax.set_xlabel(r"Coupling $g$")
    ax.set_ylabel("Relative error")
    # ax.set_title(fr"Effect of coupling at $\beta_0={args.beta0:g}$")
    ax.grid(True, which="major", alpha=0.30, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax.legend(loc="best", frameon=True)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.18, top=0.97)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--cutoff_N", type=int, default=3)
    parser.add_argument("--num_sites", type=int, default=2)
    parser.add_argument("--m_values", type=str, default="3,6,10")
    parser.add_argument(
        "--c_state_strategy",
        choices=["energy_shells", "first_mode"],
        default="energy_shells",
    )
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--hbar", type=float, default=1.0)
    parser.add_argument("--coupling", type=float, default=0.1)
    parser.add_argument(
        "--coupling_values",
        type=str,
        default="0,0.05,0.1,0.2,0.3",
    )
    parser.add_argument("--coupled_periodic", action="store_true")
    parser.add_argument("--periodic_pool", action="store_true", default=True)
    parser.add_argument(
        "--open_pool",
        action="store_false",
        dest="periodic_pool",
    )

    parser.add_argument("--beta0", type=float, default=3.0)
    parser.add_argument("--beta_min", type=float, default=0.5)
    parser.add_argument("--beta_max", type=float, default=10.0)
    parser.add_argument("--beta_num", type=int, default=12)

    parser.add_argument("--adapt_iters", type=int, default=10)
    parser.add_argument("--grad_thr", type=float, default=1e-8)
    parser.add_argument("--adapt_top_k", type=int, default=5)
    parser.add_argument("--candidate_maxiter", type=int, default=500)
    parser.add_argument("--bfgs_maxiter", type=int, default=500)
    parser.add_argument(
        "--bfgs_gtol", type=float, default=1e-10,
        help="Deprecated compatibility value; direct scans use the universal rank-gap BFGS tolerance.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--degeneracy_tol", type=float, default=1e-8)
    parser.add_argument(
        "--fidelity_eig_tol",
        type=float,
        default=1e-14,
        help="Eigenvalue tolerance used in mixed-state Uhlmann fidelities.",
    )
    parser.add_argument(
        "--figure_A_ymin",
        type=float,
        default=3e-17,
        help="Legacy option retained for compatibility; Figure A now determines logarithmic limits automatically from the plotted data.",
    )
    parser.add_argument(
        "--figure_A_ymax",
        type=float,
        default=1e-1,
        help="Legacy option retained for compatibility; Figure A now determines logarithmic limits automatically from the plotted data.",
    )
    parser.add_argument("--plot_dir", type=str, default="tepid_paper_plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    m_values = sorted(set(csv_ints(args.m_values)))
    coupling_values = csv_floats(args.coupling_values)

    beta_values = np.linspace(
        args.beta_min,
        args.beta_max,
        args.beta_num,
    )
    if not np.any(np.isclose(beta_values, args.beta0)):
        beta_values = np.sort(np.unique(np.append(beta_values, args.beta0)))

    total_dim = (args.cutoff_N + 1) ** args.num_sites
    if any(m < 1 or m > total_dim for m in m_values):
        raise ValueError(
            f"Every m must satisfy 1 <= m <= total_dim={total_dim}."
        )

    output_dir = Path(args.plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    beta0_results: dict[int, dict] = {}
    beta0_optimizers: dict[int, TEPIDGenericAdaptOptimizer] = {}

    for i, m in enumerate(m_values):
        print(
            f"\n### Fixed-beta accuracy: m={m}, "
            f"beta0={args.beta0}, g={args.coupling}"
        )
        optimizer, result = run_optimizer(
            args,
            beta=args.beta0,
            m=m,
            coupling=args.coupling,
            seed_offset=1000 + i,
        )
        beta0_results[m] = add_diagnostics(
            args,
            optimizer,
            result.to_dict(),
        )
        beta0_optimizers[m] = optimizer

    plot_state_accuracy(
        args,
        beta0_results,
        output_dir / "figure_A_state_accuracy.png",
    )
    save_json(
        output_dir / "figure_A_state_accuracy.json",
        beta0_results,
    )

    beta_payload: dict[int, dict] = {}
    for mi, m in enumerate(m_values):
        vqa_beta: list[float] = []
        vqa_error: list[float] = []

        for bi, beta in enumerate(beta_values):
            if beta <= args.beta0 + 1e-12:
                if np.isclose(beta, args.beta0):
                    result = beta0_results[m]
                else:
                    print(f"\n### Beta scan VQA: m={m}, beta={beta:g}")
                    optimizer, raw_result = run_optimizer(
                        args,
                        beta=float(beta),
                        m=m,
                        coupling=args.coupling,
                        seed_offset=2000 + 100 * mi + bi,
                    )
                    result = add_diagnostics(
                        args,
                        optimizer,
                        raw_result.to_dict(),
                    )

                vqa_beta.append(float(beta))
                vqa_error.append(
                    float(result["relative_free_energy_error"])
                )

        optimizer = beta0_optimizers[m]
        prepared_energies = beta0_results[m]["prepared_state_energies"]
        transfer_rows = [
            evaluate_fixed_unitary_at_beta(
                optimizer,
                prepared_energies,
                float(beta),
            )
            for beta in beta_values
            if beta >= args.beta0 - 1e-12
        ]

        beta_payload[m] = {
            "vqa_beta": vqa_beta,
            "vqa_relative_error": vqa_error,
            "transfer_beta": [row["beta"] for row in transfer_rows],
            "transfer_relative_error": [
                row["relative_free_energy_error"] for row in transfer_rows
            ],
            "transfer_rows": transfer_rows,
        }

    plot_beta_transfer(
        args,
        beta_payload,
        output_dir / "figure_B_beta_transfer.png",
    )
    save_json(
        output_dir / "figure_B_beta_transfer.json",
        beta_payload,
    )

    coupling_payload: dict[int, dict] = {}
    for mi, m in enumerate(m_values):
        couplings: list[float] = []
        errors: list[float] = []
        rows: list[dict] = []

        for gi, coupling in enumerate(coupling_values):
            if np.isclose(coupling, args.coupling):
                result = beta0_results[m]
            else:
                print(
                    f"\n### Coupling scan: m={m}, "
                    f"beta0={args.beta0}, g={coupling:g}"
                )
                optimizer, raw_result = run_optimizer(
                    args,
                    beta=args.beta0,
                    m=m,
                    coupling=coupling,
                    seed_offset=3000 + 100 * mi + gi,
                )
                result = add_diagnostics(
                    args,
                    optimizer,
                    raw_result.to_dict(),
                )

            couplings.append(float(coupling))
            errors.append(float(result["relative_free_energy_error"]))
            rows.append(result)

        order = np.argsort(couplings)
        coupling_payload[m] = {
            "coupling": [couplings[i] for i in order],
            "relative_free_energy_error": [errors[i] for i in order],
            "results": [rows[i] for i in order],
        }

    plot_coupling_scan(
        args,
        coupling_payload,
        output_dir / "figure_C_coupling_scan.png",
    )
    save_json(
        output_dir / "figure_C_coupling_scan.json",
        coupling_payload,
    )

    print("\nSaved:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path}")


if __name__ == "__main__":
    main()
