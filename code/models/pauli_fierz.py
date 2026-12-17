#!/usr/bin/env python3
"""H2 Pauli--Fierz direct-TEPID production, using the shared model tournament."""

from pathlib import Path
import sys
_CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_CODE / "core"), str(_CODE / "models")]

from dataclasses import asdict, dataclass
from functools import lru_cache
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'core'))
import numpy as np

from tepid_pauli_fierz import (build_pf_optimizer, pauli_fierz_model, PF_GATE_COSTS,
                              PF_RESCUE_NAMES, PF_NATIVE_BREAKDOWN, PF_NATIVE_COST_CONVENTION, native_resource_counts,
                              reference_indices, symmetry_operators)
from tepid_temperature_schedule import full_ground_state_population_grid
from jaynes_cummings_hubbard import (STRATEGIES, WINNER_SELECTION_METRIC, atomic_json,
    checked_load, task, winners, run_candidate, finalize_cell, aggregate)


def parse_max_gates(value):
    """An explicit null cap removes the native ceiling, not other stops."""
    if str(value).strip().lower() in ('none', 'unlimited'):
        return None
    try:
        cap = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError('max-gates must be a nonnegative integer or none') from exc
    if cap < 0:
        raise argparse.ArgumentTypeError('max-gates must be a nonnegative integer or none')
    return cap


@dataclass(frozen=True)
class Study:
    coupling: float = .25
    omega: float = 1.
    photon_cutoff: int = 16
    ranks: tuple[int, ...] = (3, 5, 7, 9)
    beta_count: int = 6
    eta_rank: float = .01
    max_gates: int | None = None
    restart_workers: int = 4
    routine_gate_window: int = 10
    full_reopt_gate_interval: int = 10
    adaptive_routine_gtol: bool = True
    cache_routine_prefix: bool = True
    near_rank_target_factor: float = 0.0
    candidate_selection_policy: str = 'top_k_only'
    strategy_profile: str = 'three_strategy'
    model_label = 'PF H2'
    energy_unit = 'Eh'
    plot_prefix = 'pf'

    def __post_init__(self):
        if self.candidate_selection_policy not in ('top_k_only', 'gradient_only'):
            raise ValueError('Invalid PF candidate selection policy.')
        if self.strategy_profile not in ('three_strategy', 'fresh_only'):
            raise ValueError('Invalid PF strategy profile.')
        if (self.beta_count < 2 or self.restart_workers < 1
                or (self.max_gates is not None and self.max_gates < 0)):
            raise ValueError('Invalid beta count, physical gate cap or workers.')
        if self.ranks != tuple(sorted(set(self.ranks))) or min(self.ranks) < 1:
            raise ValueError('Ranks must be positive, unique and increasing.')
        if not 0 < self.eta_rank <= 1 or max(self.ranks) > len(self.model()[1]):
            raise ValueError('Invalid rank or stopping target.')
        if self.routine_gate_window < 0 or self.full_reopt_gate_interval < 0:
            raise ValueError('Window/full-pass interval cannot be negative.')
        if self.near_rank_target_factor != 0.0:
            raise ValueError('near_rank_target_factor is retired; use 0 (disabled).')

    @property
    def adapt_iteration_limit(self):
        return None

    @lru_cache(maxsize=16)
    def model(self):
        return pauli_fierz_model(self.photon_cutoff, self.coupling, self.omega)

    @lru_cache(maxsize=16)
    def betas(self):
        return full_ground_state_population_grid(np.linalg.eigvalsh(self.model()[0]),
            count=self.beta_count, lower_population=.05, upper_population=.9, energy_scale=1.)

    def build_optimizer(self, item, **overrides):
        return build_pf_optimizer(self, item, **overrides)

    def additional_diagnostics(self, optimizer, result):
        states = np.asarray(optimizer.state_ensemble(np.asarray(result['theta_params'])))
        refs = np.asarray(optimizer.c_indices)
        leakage = {}
        for name, operator in symmetry_operators(self.photon_cutoff).items():
            eigenvalues = np.diag(operator)[refs]
            leakage[name] = float(np.max(np.linalg.norm(
                operator@states-states*eigenvalues[None,:], axis=0)))
        resources = native_resource_counts(result['selected_gates'])
        assert sum(resources.values()) == result['num_adapt_gates']
        return dict(symmetry_leakage_norms=leakage,
                    num_pool_operators=len(result['selected_gates']),
                    native_resource_counts=resources,
                    physical_gate_count=sum(resources.values()))

    def identity(self, revision):
        data = asdict(self)
        data['ranks'] = list(self.ranks)
        optimization_protocol = (
            'raw_joint_spherical_top5_four_starts_windowed_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_procedure_b_equal_pool_operations_two_order_drop_three_ordinary_unlimited_rescue_cycles_gradient_drop_relative_progress_v9_no_plateau_stop_continuation_max10_no_deeper_v1'
            f'_window_{self.routine_gate_window}'
            f'_full_every_{self.full_reopt_gate_interval}'
            f'_near_{self.near_rank_target_factor:g}'
            f'_cached_prefix_{int(self.cache_routine_prefix)}'
        )
        optimization_protocol += '_first_converged_pool_plus50_parallel_v1'
        schema = 'cv-tepid.pf-h2-tournament.v9-cdz-native-pool-operations-independent'
        if self.max_gates is None:
            schema = 'cv-tepid.pf-h2-tournament.v9-cdz-native-pool-operations-unbounded-independent'
            optimization_protocol += '_no_native_gate_cap'
        if self.candidate_selection_policy == 'gradient_only':
            schema += '.gradient-only.v1'
            optimization_protocol = optimization_protocol.replace(
                'top5_four_starts', 'gradient_only_identity_append_no_local_trials')
        if self.strategy_profile == 'fresh_only':
            schema += '.fresh-only.v1'
            optimization_protocol = optimization_protocol.replace(
                'procedure_b', 'no_continuation_seed_extension') + '_fresh_only'
        data.update(schema=schema, source_revision=revision,
            protocol=optimization_protocol,
            progress_rescue_min_fraction=0.01, optimization_count_unit='pool_operations',
            rescue_comparison_unit='pool_operations', rescue_pool_operation_count=len(PF_RESCUE_NAMES),
            bfgs_gradient_tolerance_policy='fixed_1e-10',
            bfgs_maxiter_per_invocation=500,
            adaptive_routine_gtol_compatibility_only=True,
            model='pauli_fierz_h2', energy_unit='Eh', basis='STO-3G', distance_angstrom=.74,
            electron_number=2, Sz=0, includes_triplet=True, sector_dimension=4*self.photon_cutoff,
            full_encoding_dimension=16*self.photon_cutoff,
            exact_reference_scope='full_Ne2_Sz0_sector_at_recorded_photon_cutoff',
            dipole_self_energy='square_of_finite_orbital_projected_dipole',
            population_window=[.05,.9], betas=list(self.betas()), initialization='raw',
            initial_weight_strategy='diagonal_boltzmann', weight_mode='joint_spherical',
            progress_rescue_gradient_drop_orders=2, progress_rescue_gradient_persistence=3,
            progress_rescue_cooldown=10, progress_rescue_stall_patience=None,
            progress_rescue_reference='maximum_ordinary_iteration_pool_gradient',
            progress_rescue_progress='(F_previous_retained-F_retained)/abs(F_previous_retained)',
            second_level_checkpoint_iterations=[], continuation_max_inherited_iteration=10,
            continuation_checkpoint_iteration=(None if self.strategy_profile == 'fresh_only' else 10),
            continuation_seed_procedure=('disabled_fresh_only' if self.strategy_profile == 'fresh_only'
                                         else 'procedure_b_separate_extension'),
            candidate_screening_scope=('none' if self.candidate_selection_policy == 'gradient_only'
                                       else 'new_gate_only'),
            adapt_iteration_limit=self.adapt_iteration_limit,
            winner_selection_metric=WINNER_SELECTION_METRIC, gate_native_costs=PF_GATE_COSTS,
            native_resource_breakdown=PF_NATIVE_BREAKDOWN,
            gate_cost_convention=PF_NATIVE_COST_CONVENTION,
            z_conditioned_displacement_is_native=True,
            rescue_block=list(PF_RESCUE_NAMES), rescue_native_cost=sum(PF_GATE_COSTS[n] for n in PF_RESCUE_NAMES),
            symmetry_capacity_audit=self.capacity_audit(), cutoff_converged=False)
        return data

    @lru_cache(maxsize=16)
    def capacity_audit(self):
        """Diagnostic only; never supplies targets or selects references."""
        h, _ = self.model()
        symmetries = symmetry_operators(self.photon_cutoff)
        # Diagonalize each conserved spin/parity block separately, avoiding
        # arbitrary cross-block rotations in a degenerate full diagonalization.
        rows = []
        for spin in (0, 2):
            for parity in (-1, 1):
                mask = np.flatnonzero((np.diag(symmetries['S2']) == spin)
                                     & (np.diag(symmetries['parity']) == parity))
                rows.extend((float(e), spin, parity) for e in np.linalg.eigvalsh(h[np.ix_(mask,mask)]))
        rows.sort()
        result = {}
        for m in self.ranks:
            refs = reference_indices(self.photon_cutoff, m, self.omega)
            keys = ((0,-1),(0,1),(2,-1),(2,1))
            exact = {str(k):sum((s,p)==k for _,s,p in rows[:m]) for k in keys}
            prepared = {str(k):sum((int(symmetries['S2'][i,i]),int(symmetries['parity'][i,i]))==k
                                  for i in refs) for k in keys}
            result[str(m)] = dict(exact_capacity=exact, reference_capacity=prepared,
                                  matches=exact==prepared)
        return result


def _main_fixed_references():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('status','run-candidate','finalize-cell','aggregate'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    parser.add_argument('--coupling', type=float, default=.25)
    parser.add_argument('--omega', type=float, default=1.)
    parser.add_argument('--photon-cutoff', type=int, default=16)
    parser.add_argument('--max-gates', type=parse_max_gates, default=None,
                        help='Nonnegative native gate cap, or none for no fixed ceiling (default: none)')
    parser.add_argument('--beta-index', type=int)
    parser.add_argument('--rank-index', type=int)
    parser.add_argument('--strategy', choices=STRATEGIES)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--gate-selection', choices=('top_k_only', 'gradient_only'),
                        default='top_k_only')
    parser.add_argument('--strategy-profile', choices=('three_strategy', 'fresh_only'),
                        default='three_strategy')
    args = parser.parse_args()
    study = Study(coupling=args.coupling, omega=args.omega, photon_cutoff=args.photon_cutoff,
                  max_gates=args.max_gates,
                  candidate_selection_policy=args.gate_selection,
                  strategy_profile=args.strategy_profile,
                  restart_workers=int(os.environ.get('TEPID_CANDIDATE_RESTART_WORKERS','4')))
    identity = study.identity(args.source_revision)
    if not all(row['matches'] for row in identity['symmetry_capacity_audit'].values()):
        raise ValueError('Reference symmetry capacities do not match the exact low-rank target; '
                         'do not silently run an unreachable benchmark.')
    manifest = args.output_dir/'run_manifest.json'
    if manifest.exists():
        checked_load(manifest, identity)
    else:
        atomic_json(manifest, dict(identity=identity))
    if args.command == 'status':
        rows = winners(study,args.output_dir,args.source_revision)
        import json
        print(json.dumps(dict(identity=identity,finalized_cells=len(rows),total_cells=study.beta_count*len(study.ranks),
            met_target=sum(r['diagnostics']['met_rank_target'] for r in rows)),indent=2))
    elif args.command == 'aggregate':
        print(aggregate(study,args.output_dir,args.source_revision,args.allow_partial))
    else:
        if args.beta_index is None or args.rank_index is None:
            parser.error('Candidate/finalization require beta/rank indices.')
        item = task(study,args.beta_index,args.rank_index)
        if args.command == 'run-candidate':
            if args.strategy is None:
                parser.error('run-candidate requires --strategy')
            run_candidate(study,args.output_dir,item,args.strategy,args.source_revision)
        else:
            finalize_cell(study,args.output_dir,item,args.source_revision)


def main():
    if "--reference-updates" in sys.argv:
        sys.argv.remove("--reference-updates")
        from pf_reference_workflow import main as run_reference_scan
        run_reference_scan()
    else:
        _main_fixed_references()


if __name__ == '__main__':
    main()
