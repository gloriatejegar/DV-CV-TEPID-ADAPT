#!/usr/bin/env python3
"""Export four portable JCH plotting JSON files from the December reported results.

This is a data-validation/export script, not an optimization. Supply the
collected source package with --source-root when it is not in source_results.
The plotting scripts need only the adjacent JSON files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
DEFAULT_SOURCE = BASE/'source_results'
SOURCE_REVISION = '66af6ffa4f52939cbbc335bd6148faa8e264b02f'
CASES = (
    ('jch_j05_d0', .5, 0., 62378237),
    ('jch_j15_d0', 1.5, 0., 62370702),
    ('jch_j05_d2', .5, 2., 62370707),
    ('jch_j15_d2', 1.5, 2., 62370709),
)
RANKS = (3, 5, 7, 9)


def rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def require_close(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=2e-11, abs_tol=2e-10):
        raise ValueError(f'Inconsistent saved values: {actual} != {expected}')


def independent_spectrum(hopping: float, detuning: float) -> np.ndarray:
    """NumPy-only construction of the complete Q=3, D=4 Hamiltonian H'."""
    basis = [(q, n) for q in itertools.product((0, 1), repeat=3)
             for n in itertools.product(range(4), repeat=3) if sum(q)+sum(n) == 3]
    if len(basis) != 38:
        raise ValueError('Expected complete sector dimension 38')
    index = {state: i for i, state in enumerate(basis)}
    h = np.zeros((38, 38))
    for i, (q, n) in enumerate(basis):
        h[i, i] = detuning*sum(q)
        for site in range(3):
            qq, nn = list(q), list(n)
            if q[site] == 0 and n[site] > 0:
                qq[site], nn[site] = 1, n[site]-1
                h[index[(tuple(qq), tuple(nn))], i] += math.sqrt(n[site])
            elif q[site] == 1 and n[site] < 3:
                qq[site], nn[site] = 0, n[site]+1
                h[index[(tuple(qq), tuple(nn))], i] += math.sqrt(n[site]+1)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for dst, src in ((a, b), (b, a)):
                if n[src] > 0 and n[dst] < 3:
                    nn = list(n)
                    nn[dst] += 1
                    nn[src] -= 1
                    h[index[(q, tuple(nn))], i] -= hopping*math.sqrt(n[src]*(n[dst]+1))
    if not np.allclose(h, h.T, atol=1e-14):
        raise ValueError('Hamiltonian is not Hermitian')
    return np.linalg.eigvalsh(h)


def export(source: Path, case_index: int, config: tuple) -> None:
    slug, hopping, detuning, job_id = config
    folder = source/f'results/jch_case{case_index}'
    manifest_path = source/'provenance/jch/input_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    sources = [folder/'selected_records.json', folder/'selected_results.csv',
               folder/'state_accuracy.csv', folder/'run_manifest.json']
    for path in sources:
        relative = path.relative_to(source).as_posix()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest['files'][relative]['sha256']:
            raise ValueError(f'Input hash mismatch: {relative}')
    saved = json.loads(sources[0].read_text())
    identity = saved['identity']
    expected = dict(source_revision=SOURCE_REVISION, num_sites=3, total_excitation=3,
                    boson_cutoff=4, sector_dimension=38, sector_complete=True,
                    ranks=list(RANKS), g=1., J_over_g=hopping, delta_over_g=detuning,
                    periodic=True, initialization='raw', eta_rank=.01,
                    max_gates=None, adapt_iteration_limit=None,
                    gate_pool_version='fixed_q_kerr_cross_kerr_v1',
                    candidate_selection_policy='top_k_only')
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{slug}: unexpected archived run identity')
    if not saved['complete'] or manifest['source_revision'] != SOURCE_REVISION:
        raise ValueError(f'{slug}: incomplete or different-source results')
    if (len(identity['gate_pool']) != 24
            or set(identity['gate_native_costs']) != set(identity['gate_pool'])
            or any(cost != 1 for cost in identity['gate_native_costs'].values())
            or 'unbounded_independent_strategies_v1' not in identity['protocol']):
        raise ValueError(f'{slug}: unexpected gate pool/costs or tournament protocol')
    job = manifest['cases'][case_index]
    if (int(job['job_id']) != job_id or job['accounting']['state'] != 'COMPLETED'
            or job['accounting']['exit_code'] != '0:0'):
        raise ValueError(f'{slug}: unexpected scheduler provenance')
    levels = np.asarray(saved['eigenvalues'], dtype=float)
    if not np.allclose(levels, independent_spectrum(hopping, detuning), atol=2e-11):
        raise ValueError(f'{slug}: independent exact-spectrum check failed')
    winners = {(w['beta'], w['m']): w for w in saved['winners']}
    cells = []
    for row in rows(sources[1]):
        beta, rank = float(row['beta_g']), int(row['m'])
        w = winners[(beta, rank)]
        if w['gate_synchronized_tournament'] or w['shared_gate_target'] is not None:
            raise ValueError(f'{slug}: expected independent strategy growth')
        gap, trunc = float(row['delta_F_opt']), float(row['delta_F_trunc'])
        target = max(.01*max(0., trunc), 1e-10)
        met = row['met_target'] == 'True'
        if (not met or gap > target or not w['diagnostics']['met_rank_target']
                or row['stopping_reason'] != 'rank_error_below_truncation_budget'):
            raise ValueError(f'{slug}: unexpected nonconverged selected cell')
        if int(row['Ng']) != w['num_adapt_gates'] or int(row['Ng']) != len(w['selected_gates']):
            raise ValueError(f'{slug}: selected physical-gate count mismatch')
        if row['strategy'] != w['strategy'] or w['weight_mode'] != 'joint_spherical':
            raise ValueError(f'{slug}: inconsistent strategy or weight mode')
        for csv_key, record_key in (('F_over_g', 'free_energy'), ('E_over_g', 'energy'),
                                     ('entropy', 'entropy'), ('delta_F_opt', 'circuit_optimization_gap'),
                                     ('delta_F_trunc', 'rank_truncation_gap')):
            require_close(float(row[csv_key]), w[record_key])
        for key in ('full_gibbs_fidelity', 'rank_gibbs_fidelity'):
            require_close(float(row[key]), w['diagnostics'][key])
        cells.append(dict(beta_g=beta, rank=rank, strategy=row['strategy'],
            free_energy_g=float(row['F_over_g']), energy_g=float(row['E_over_g']),
            entropy_S_over_kB=float(row['entropy']),
            full_gibbs_fidelity=float(row['full_gibbs_fidelity']),
            rank_gibbs_fidelity=float(row['rank_gibbs_fidelity']), met_target=met,
            num_physical_gates=int(row['Ng']), delta_F_opt_g=gap,
            delta_F_trunc_g=trunc, rank_target_g=target,
            stopping_reason=row['stopping_reason']))
    accuracy = []
    for row in rows(sources[2]):
        beta, rank = float(row['beta_g']), int(row['m'])
        if beta != identity['betas'][-1] or row['met_target'] != 'True':
            raise ValueError(f'{slug}: unexpected accuracy temperature/target flag')
        w, point = winners[(beta, rank)], row['point']
        d = w['diagnostics']
        if point.isdigit():
            index = int(point)
            exact = d['exact_eigenvalues'][index]
            inf = 1.-d['state_fidelities'][index]
            error = abs(d['branch_energies'][index]-exact)/max(abs(exact), 1e-12)
            point = f'state_{index}'
            error_kind = 'relative_mean_energy_error'
        elif point == 'rho_G_m':
            index = None
            inf = 1.-d['rank_gibbs_fidelity']
            error = abs(w['circuit_optimization_gap'])/max(abs(w['exact_rank_m_free_energy']), 1e-12)
            error_kind = 'relative_free_energy_error'
        elif point == 'rho_G':
            index = None
            inf = 1.-d['full_gibbs_fidelity']
            error = abs(w['free_energy']-w['exact_free_energy'])/max(abs(w['exact_free_energy']), 1e-12)
            error_kind = 'relative_free_energy_error'
        else:
            raise ValueError(f'{slug}: unknown accuracy point {point}')
        require_close(float(row['infidelity']), inf)
        require_close(float(row['relative_error']), error)
        accuracy.append(dict(rank=rank, point=point, state_index=index,
            infidelity=float(row['infidelity']), relative_energy_error=float(row['relative_error']),
            relative_error_kind=error_kind, beta_g=beta, met_target=True))
    payload = dict(schema_version='cv-tepid-jch-plot-data-v2-kerr-cross-kerr',
        data_kind='validated derived plotting export (not solver checkpoint)',
        model='jch', case=dict(J_over_g=hopping, delta_over_g=detuning, g=1.,
            num_sites=3, total_excitation_Q=3, local_cutoff_D=4,
            sector_dimension=38, complete_sector=True, periodic=True),
        job_id=job_id, source_revision=SOURCE_REVISION, ranks=list(RANKS),
        beta_grid_g=identity['betas'], exact_eigenvalues_g=levels.tolist(),
        selected_cells=sorted(cells, key=lambda p:(p['beta_g'], p['rank'])),
        state_accuracy=accuracy, protocol=identity['protocol'], initialization='raw',
        initial_weight_strategy='diagonal_boltzmann', weight_mode='joint_spherical',
        eta_rank=.01, max_physical_gates=None, main_additional_iteration_limit=None,
        historical_shared_first_success_ceiling=False,
        independent_strategy_growth=True, gate_pool_version=identity['gate_pool_version'],
        gate_pool=identity['gate_pool'], gate_native_costs=identity['gate_native_costs'],
        energy_convention='Hprime = H_JCH - omega_c*Q; energies and free energies in units of g',
        fidelity_convention='squared Uhlmann; branches use exact degenerate energy eigenspaces',
        observable_precision='full precision from archived selected-result and accuracy CSV/JSON files',
        exact_spectrum_provenance='Saved 38-level spectrum independently reconstructed with NumPy',
        runtime=job['accounting']['elapsed'],
        source_files=[dict(path_from_source=path.relative_to(source).as_posix(),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sources+[manifest_path]])
    expected_cells = {(b, rank) for b in identity['betas'] for rank in RANKS}
    if (len(cells) != 24 or {(p['beta_g'], p['rank']) for p in cells} != expected_cells
            or len(accuracy) != 32):
        raise ValueError(f'{slug}: incomplete or duplicate data grid')
    # Use the exact same portable validator that the plotting script uses.
    from plot_four_panels import validate_payload
    validate_payload(payload, description=slug)
    target_path = BASE/'data'/f'{slug}.json'
    target_path.parent.mkdir(exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'{target_path}: 24 cells and 32 accuracy points validated')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE,
        help='Local selected-result source folder containing results/ and provenance/.')
    args = parser.parse_args()
    for case_index, config in enumerate(CASES):
        export(args.source_root, case_index, config)


if __name__ == '__main__':
    main()
