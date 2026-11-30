#!/usr/bin/env python3
"""Run and replay one bounded rank-3 cell with each model's paper settings."""
import argparse
from dataclasses import fields
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from run import ROOT, cases, checked_output, code_fingerprint, environment, load_json, runtime_versions

TEST_CASES = dict(bh='bh_m1', bkc_kerr='bkc_um05', jch='jch_j05_d0', pf='pf_d16')
GATE_LIMITS = dict(bh=12, bkc_kerr=12, jch=12, pf=14)
TEST_BETAS = dict(bh=0, bkc_kerr=0, jch=0, pf=5)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=TEST_CASES)
    parser.add_argument('--source-revision', required=True)
    parser.add_argument('--work-dir', type=Path, default=ROOT/'runs/smoke')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    case = TEST_CASES[args.model]
    spec = cases()[case]
    work = checked_output(args.work_dir)
    output = work/case
    output.mkdir(parents=True, exist_ok=True)
    env = environment(spec, work)
    env.update(TEPID_LOOKAHEAD_WORKERS='1', TEPID_CANDIDATE_RESTART_WORKERS='4')
    os.environ.clear()
    os.environ.update(env)
    beta_index = TEST_BETAS[args.model]
    identity = dict(kind='bounded_smoke_test', case=case, beta_index=beta_index, rank_index=0,
                    gate_limit=GATE_LIMITS[args.model], source_revision=args.source_revision,
                    code_fingerprint=code_fingerprint(), runtime=runtime_versions(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    identity_path = output/'smoke_identity.json'
    if identity_path.exists() and load_json(identity_path) != identity:
        raise ValueError('Test settings changed. Choose a new work directory.')
    write_json(identity_path, identity)
    # Check the uncapped paper model and all six temperatures independently.
    checked = subprocess.run([sys.executable, str(ROOT/'jobs/check_case.py'), case,
        '--work-dir', str(work)], capture_output=True, text=True, check=True)
    write_json(output/'model_check.json', json.loads(checked.stdout.strip().splitlines()[-1]))
    sys.path[:0] = [str(ROOT/'code/core'), str(ROOT/'code/models')]
    import numpy as np
    import jax
    import jax.numpy as jnp
    from tepid_ho_ansatz import pool_tuples_to_specs

    limit = GATE_LIMITS[args.model]
    revision = code_fingerprint()
    if args.model in ('bh', 'bkc_kerr'):
        if args.model == 'bkc_kerr':
            os.environ['TEPID_MAX_ADAPT_GATES'] = str(limit)
        driver = importlib.import_module('bose_hubbard' if args.model == 'bh' else 'bkc_kerr')
        driver.configure()
        workflow = driver.tournament
        workflow.configure_runtime_temperature_grid()
        workflow.MAX_ADAPT_GATES = limit
        # Keep the diagnostic BH cap out of the production protocol identity.
        if args.model == 'bh':
            workflow.SCHEMA_VERSION += f'.smoke-maxg{limit}'
            workflow.PROTOCOL += f'_smoke_maxg{limit}'
        item = workflow.grid_task(0, 0) if args.model == 'bh' else workflow.task(0, 0)
        winner_path = workflow.winner_path(output, item)
        if not args.verify_only:
            workflow.run_candidate(output_dir=output, beta_index=0, rank_index=0,
                strategy='fresh_start', source_revision=revision, force=False)
            workflow.finalize_cell(output_dir=output, beta_index=0, rank_index=0,
                source_revision=revision, force=False)
        row = load_json(winner_path)
        if args.model == 'bh':
            from tepid_ho_optimization import TEPIDResult
            saved = {f.name: row[f.name] for f in fields(TEPIDResult)}
            options = workflow.optimizer_namespace(item, workflow.ADAPT_TOP_K)
            options.rank_error_stop_ratio = workflow.RANK_ERROR_STOP_RATIO
            options.rank_error_stop_floor = workflow.RANK_ERROR_STOP_FLOOR
            options.rank_error_stop_min_iterations = 0
            optimizer, _ = workflow.run_optimizer(options, beta=item['beta'], m=item['rank'],
                lambda_bh=driver.LAMBDA_BH, completed_result=saved)
        else:
            optimizer = workflow.build_optimizer(item, row['seed'])
    else:
        import jaynes_cummings_hubbard as workflow
        if args.model == 'pf':
            from pauli_fierz import Study
            study = Study(photon_cutoff=16, max_gates=limit, strategy_profile='fresh_only')
        else:
            study = workflow.Study(case=0, max_gates=limit)
        item = workflow.task(study, beta_index, 0)
        winner_path = workflow.cell_path(output, item)/'winner.json'
        if not args.verify_only:
            workflow.run_candidate(study, output, item, 'fresh_start', revision)
            workflow.finalize_cell(study, output, item, revision)
        row = load_json(winner_path)
        optimizer, _ = workflow.make_optimizer(study, item)

    # Replay the saved reported circuit without running BFGS again.
    optimizer.selected_gates = pool_tuples_to_specs(row['selected_gates'], optimizer.num_sites)
    theta, weights = jnp.asarray(row['theta_params']), jnp.asarray(row['weight_params'])
    states = np.asarray(optimizer.state_ensemble(theta))
    mu = np.asarray(optimizer.probabilities(weights, theta))
    energy, entropy, free_energy = map(float, optimizer.energy_entropy_free_energy(weights, theta))
    gram_error = float(np.max(np.abs(states.conj().T@states-np.eye(3))))
    np.testing.assert_allclose(mu, row['mu'], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose([energy, entropy, free_energy],
        [row['energy'], row['entropy'], row['free_energy']], atol=1e-9, rtol=1e-10)
    assert jax.config.x64_enabled and jax.default_backend() == 'cpu'
    assert gram_error < 1e-9 and np.isfinite(states).all()
    assert len(mu) == 3 and min(mu) >= 0 and abs(mu.sum()-1) < 1e-12
    assert 0 < row['num_adapt_gates'] == optimizer.physical_gate_count() <= limit
    assert row['adapt_steps_completed'] > 0
    assert free_energy < row['initial_weight_free_energy']-1e-8
    assert free_energy >= row['exact_rank_m_free_energy']-1e-8
    assert abs(free_energy-(energy-entropy/item['beta'])) < 1e-9
    report = dict(identity=identity, passed=True, beta=item['beta'], rank=3,
        dimension=optimizer.total_dim, devices=[str(device) for device in jax.devices()],
        num_gates=row['num_adapt_gates'], pool_operations=len(row['selected_gates']),
        stopping_reason=row['stopping_reason'], gram_error=gram_error,
        replay_free_energy_error=abs(free_energy-row['free_energy']),
        free_energy=free_energy, initial_free_energy=row['initial_weight_free_energy'],
        circuit_optimization_gap=row['circuit_optimization_gap'],
        rank_error_stop_threshold=row['rank_error_stop_threshold'],
        winner=str(winner_path), slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    write_json(output/'smoke_report.json', report)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
