#!/usr/bin/env python3
"""Export portable PF plot data from archived uncapped selected results.

Plotting needs only the adjacent data/*.json, not these original records.
This exporter validates hashes, thermodynamics, native counts and diagnostics.
It never optimizes, edits the source archive, or accesses a cluster.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

from plot_four_panels import exact_thermal, validate_payload

BASE = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path('C:/Users/TESTER/Documents/CV_TEPID_ADAPT/output/pdf/pf_results_refresh_20261112/source')
REVISION = 'c8835ed123d15da8f672cf04845dcb782984ca06'
RANKS = (3, 5, 7, 9)
CASES = {
    16: (61060195, '00:53:52', 'cfedf2430b71446c54a57276e55629c481777815e938eb3e362207c7f5dc9716'),
    32: (61060196, '01:21:22', 'b148ce46cb11a638e25027b79a5a5d15e91ce6faa80e192c3808686b5396bffc'),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float) -> None:
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=2e-12),
            f'Inconsistent saved values: {actual} != {expected}')


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def export(source: Path, cutoff: int) -> dict:
    job_id, runtime, expected_hash = CASES[cutoff]
    selected_path = source/f'results/pf_d{cutoff}/selected_records.json'
    raw = selected_path.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    require(actual_hash == expected_hash, f'Archived selected-record hash changed: {selected_path}')
    saved = json.loads(raw)
    identity = saved['identity']
    expected = dict(source_revision=REVISION, model='pauli_fierz_h2',
        schema='cv-tepid.pf-h2-tournament.v9-cdz-native-pool-operations-unbounded-independent',
        photon_cutoff=cutoff,
        sector_dimension=4*cutoff, ranks=list(RANKS), eta_rank=.01,
        max_gates=None, adapt_iteration_limit=None, initialization='raw',
        optimization_count_unit='pool_operations', rescue_comparison_unit='pool_operations',
        z_conditioned_displacement_is_native=True, rescue_native_cost=27,
        initial_weight_strategy='diagonal_boltzmann', weight_mode='joint_spherical',
        coupling=.25, omega=1., distance_angstrom=.74, basis='STO-3G',
        electron_number=2, Sz=0, includes_triplet=True,
        bfgs_gradient_tolerance_policy='fixed_1e-10', bfgs_maxiter_per_invocation=500,
        continuation_seed_procedure='procedure_b_separate_extension')
    require(all(identity.get(k) == v for k, v in expected.items()),
            f'D={cutoff}: unexpected archived run identity')
    require(identity['gate_native_costs']['PFBQ'] == 8
            and identity['gate_native_costs']['PFAQ'] == 14,
            'Unexpected CD_Z resource convention')
    require(saved['complete'] and len(saved['winners']) == 24, 'Incomplete PF scan')
    require(all(row['matches'] for row in identity['symmetry_capacity_audit'].values()),
            'Symmetry capacity audit failed')
    levels = np.asarray(saved['eigenvalues'], dtype=float)
    betas = identity['betas']
    cells, accuracy = [], []
    for w in sorted(saved['winners'], key=lambda p: (p['beta'], p['m'])):
        beta, rank, diag = w['beta'], w['m'], w['diagnostics']
        full = exact_thermal(levels, beta, None)
        retained = exact_thermal(levels, beta, rank)
        close(w['exact_free_energy'], full['free_energy_Eh'])
        close(w['exact_rank_m_free_energy'], retained['free_energy_Eh'])
        gap = w['circuit_optimization_gap']
        truncation = w['rank_truncation_gap']
        close(gap, w['free_energy']-retained['free_energy_Eh'])
        close(truncation, retained['free_energy_Eh']-full['free_energy_Eh'])
        close(w['free_energy'], w['energy']-w['entropy']/beta)
        target = max(.01*max(0., truncation), 1e-10)
        close(w['rank_error_stop_threshold'], target)
        require(gap <= target and diag['met_rank_target'], 'Unexpected target miss')
        require(w['stopping_reason'] == 'rank_error_below_truncation_budget',
                'Unexpected stopping reason')
        require(diag['gram_error'] < 1e-10, 'Prepared references lost orthogonality')
        require(max(diag['symmetry_leakage_norms'].values()) < 1e-10,
                'Symmetry leakage in selected result')
        cost = sum(identity['gate_native_costs'][g[0]] for g in w['selected_gates'])
        require(cost == w['num_adapt_gates'] == diag['physical_gate_count']
                == sum(diag['native_resource_counts'].values()), 'Native-count mismatch')
        require(w['gate_synchronized_tournament'] is False
                and w['num_pool_operators'] == len(w['selected_gates'])
                and w['strategy'] == w['winning_strategy'],
                'Unexpected strategy selection metadata')
        cells.append(dict(beta_Eh=beta, rank=rank, strategy=w['strategy'],
            free_energy_Eh=w['free_energy'], energy_Eh=w['energy'],
            entropy_S_over_kB=w['entropy'], full_gibbs_fidelity=diag['full_gibbs_fidelity'],
            rank_gibbs_fidelity=diag['rank_gibbs_fidelity'], met_target=True,
            num_native_gates=cost, num_logical_pool_operations=len(w['selected_gates']),
            native_resource_counts=diag['native_resource_counts'],
            delta_F_opt_Eh=gap, delta_F_trunc_Eh=truncation, rank_target_Eh=target,
            stopping_reason=w['stopping_reason']))
        if beta != betas[-1]:
            continue
        for k in range(rank):
            exact_energy = diag['exact_eigenvalues'][k]
            accuracy.append(dict(rank=rank, point=f'state_{k}', state_index=k,
                infidelity=1.-diag['state_fidelities'][k],
                relative_error=abs(diag['branch_energies'][k]-exact_energy)/max(abs(exact_energy), 1e-12),
                relative_error_kind='relative_mean_energy_error', beta_Eh=beta, met_target=True))
        for point, fidelity, reference in (
                ('rho_G_m', 'rank_gibbs_fidelity', 'exact_rank_m_free_energy'),
                ('rho_G', 'full_gibbs_fidelity', 'exact_free_energy')):
            accuracy.append(dict(rank=rank, point=point, state_index=None,
                infidelity=1.-diag[fidelity],
                relative_error=abs(w['free_energy']-w[reference])/max(abs(w[reference]), 1e-12),
                relative_error_kind='relative_free_energy_error', beta_Eh=beta, met_target=True))
    source_paths = (selected_path, selected_path.with_name('run_manifest.json'),
                    selected_path.with_name('scheduler.json'))
    manifest = json.loads(source_paths[1].read_text(encoding='utf-8'))
    require(manifest['identity'] == identity, 'Run manifest identity mismatch')
    scheduler = json.loads(source_paths[2].read_text(encoding='utf-8'))
    require(int(scheduler['job_id']) == job_id and scheduler['scheduler_state'] == 'COMPLETED'
            and scheduler['exit_code'] == '0:0' and scheduler['runtime'] == runtime
            and scheduler['time_limit'] == '12:00:00'
            and scheduler['selected_record_sha256'] == actual_hash,
            'Scheduler provenance disagrees with the archived scan')
    payload = dict(schema_version='cv-tepid-pf-plot-data-v1',
        data_kind='validated derived plotting export (not solver checkpoint)',
        model='pauli_fierz_h2', case=dict(photon_cutoff_D=cutoff,
            sector_dimension=4*cutoff, electron_number=2, Sz=0, includes_triplet=True,
            includes_both_combined_parities=True, basis='STO-3G', distance_angstrom=.74,
            coupling_lambda=.25, omega_Eh=1.),
        job_id=job_id, runtime=runtime, source_revision=REVISION, ranks=list(RANKS),
        beta_grid_Eh=betas, exact_eigenvalues_Eh=levels.tolist(), selected_cells=cells,
        state_accuracy=accuracy, protocol=identity['protocol'], initialization='raw',
        initial_weight_strategy='diagonal_boltzmann', weight_mode='joint_spherical',
        eta_rank=.01, max_native_gates=None, main_additional_iteration_limit=None,
        gate_synchronized_tournament=False, native_cost_convention=identity['gate_cost_convention'],
        optimization_count_unit='pool_operations', rescue_comparison_unit='pool_operations',
        scheduler=scheduler,
        energy_convention='Hartree; includes nuclear repulsion; omits constant photon zero-point energy',
        dipole_self_energy=identity['dipole_self_energy'],
        fidelity_convention='squared Uhlmann; branches use exact degenerate energy eigenspaces',
        state_fidelity_convention=saved['winners'][0]['diagnostics']['state_fidelity_convention'],
        observable_precision='full precision from selected reported records',
        exact_spectrum_provenance='Saved complete Ne=2,Sz=0 spectrum at the recorded photon cutoff',
        cutoff_converged=False, full_run_identity=identity,
        source_files=[dict(path_from_source=p.relative_to(source).as_posix(),
                           sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_paths],
        original_analysis_sha256=actual_hash)
    require(len(accuracy) == 32, 'Incomplete final-temperature accuracy array')
    validate_payload(payload, description=f'pf_d{cutoff}')
    write_json(BASE/f'data/pf_d{cutoff}.json', payload)
    # Also provide ordinary tables for analysis without parsing nested JSON.
    for suffix, table in (('selected_results', cells), ('state_accuracy', accuracy)):
        keys = [k for k, v in table[0].items() if not isinstance(v, dict)]
        with (BASE/f'data/pf_d{cutoff}_{suffix}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(table)
    print(f'pf_d{cutoff}: {len(cells)} selected cells, {len(accuracy)} accuracy points; all met target')
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    payloads = [export(args.source_root, d) for d in CASES]
    warm_beta = payloads[0]['beta_grid_Eh'][0]
    spectra = [np.asarray(p['exact_eigenvalues_Eh']) for p in payloads]
    warm_cutoff_difference = abs(exact_thermal(spectra[0], warm_beta, None)['free_energy_Eh']
        - exact_thermal(spectra[1], warm_beta, None)['free_energy_Eh'])
    write_json(BASE/'data/validation.json', dict(selected_cells=48, target_met=48,
        source_revision=REVISION, jobs={str(p['case']['photon_cutoff_D']):p['job_id'] for p in payloads},
        max_selected_native_gates={str(p['case']['photon_cutoff_D']):max(c['num_native_gates']
            for c in p['selected_cells']) for p in payloads},
        matched_warm_beta_Eh=warm_beta, matched_warm_cutoff_delta_F_Eh=warm_cutoff_difference,
        max_native_gates=None, main_additional_iteration_limit=None,
        no_optimizer_or_cluster_access=True,
        plotting_exports={f'pf_d{d}.json':hashlib.sha256((BASE/f'data/pf_d{d}.json').read_bytes()).hexdigest()
                          for d in CASES}))


if __name__ == '__main__':
    main()
