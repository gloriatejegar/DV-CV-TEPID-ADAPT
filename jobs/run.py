#!/usr/bin/env python3
"""Run thermal-state preparation grids with the final model implementations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ('fresh_start', 'adaptive_temperature_continuation', 'adaptive_rank_continuation')
MODEL_FILES = dict(bh='bose_hubbard.py', bkc_kerr='bkc_kerr.py',
                   jch='jaynes_cummings_hubbard.py', pf='pauli_fierz.py',
                   pf_rank_scan='pauli_fierz.py')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cases():
    return load_json(ROOT/'jobs/cases.json')['cases']


def code_fingerprint():
    """Identify the code actually being executed, without a source catalog."""
    digest = hashlib.sha256()
    for path in sorted([*(ROOT/'code').rglob('*.py'),Path(__file__).resolve()]):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_versions():
    return {name:importlib.metadata.version(name) for name in ('jax','jaxlib','numpy','scipy')}


def environment(spec, work_root):
    env = os.environ.copy()
    # Reproduction settings must not inherit an unrelated study's controls.
    for key in tuple(env):
        if key.startswith(('TEPID_', 'BKC_', 'JCH_', 'PF_')) or key == 'BH_LAMBDA_BH':
            env.pop(key)
    env.update(JAX_ENABLE_X64='true', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    env.setdefault('JAX_PLATFORMS', 'cpu')
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    env['MPLCONFIGDIR'] = str(work_root/'_cache/matplotlib')
    env.update(spec.get('environment', {}))
    return env


def command(spec, action, output, cell=None, strategy=None):
    entry = ROOT/'code/models'/MODEL_FILES[spec['model']]
    if spec['model'] == 'pf_rank_scan':
        cmd = [sys.executable, '-u', str(entry), '--reference-updates', action,
               '--output', str(output), '--cutoff', '32',
               '--eta-rank', '0.1', '--absolute-floor', '0.0001',
               '--ranks', *map(str, spec['ranks'])]
    else:
        cmd = [sys.executable, '-u', str(entry), action,
               '--output-dir', str(output)]
        cmd += spec.get('arguments', [])
        if spec['model'] in ('jch', 'pf') or action in ('run-candidate', 'finalize-cell'):
            cmd += ['--source-revision', code_fingerprint()]
        if action == 'aggregate' and spec['model'] in ('jch', 'pf'):
            cmd += ['--allow-partial']
    if cell is not None:
        cmd += ['--beta-index', str(cell[0]), '--rank-index', str(cell[1])]
    if strategy is not None:
        cmd += ['--strategy', strategy]
    return cmd


def plan(spec):
    """Topological waves preserve both temperature and rank parent dependencies."""
    for wave in range(len(spec['betas']) + len(spec['ranks']) - 1):
        cells = [(bi, wave-bi) for bi in range(len(spec['betas']))
                 if 0 <= wave-bi < len(spec['ranks'])]
        yield cells


def checked_output(work_root):
    work_root = work_root.resolve()
    if work_root == ROOT or work_root in ROOT.parents:
        raise ValueError('Choose a work directory below the repository or a separate scratch directory.')
    for protected in (ROOT/'paper_data_and_plots', ROOT/'code', ROOT/'jobs', ROOT/'tests', ROOT/'docs'):
        if work_root == protected or protected in work_root.parents:
            raise ValueError('Choose a work directory outside the committed source and paper results.')
    return work_root


def execute(cmd, env, log=None, *, dry_run=False, slurm_steps=False, cpus=8, memory=None):
    if slurm_steps:
        if not env.get('SLURM_JOB_ID'):
            raise ValueError('--slurm-steps requires a Slurm allocation.')
        prefix = ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
                  f'--cpus-per-task={cpus}', '--cpu-bind=cores']
        if memory:
            prefix.append(f'--mem={memory}')
        cmd = prefix + cmd
    if dry_run:
        print(shlex.join(cmd), flush=True)
        return
    if log is None:
        result = subprocess.run(cmd, cwd=ROOT, env=env)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a', encoding='utf-8') as stream:
            stream.write('\n'+shlex.join(cmd)+'\n')
            stream.flush()
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        detail = 'Checkpoint yield; rerun with the same work directory.' if result.returncode == 75 else 'See the task log.'
        raise RuntimeError(f'Worker exit {result.returncode}. {detail} {log or ""}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('list', 'status', 'run', 'aggregate'))
    parser.add_argument('case', nargs='?', choices=tuple(cases()))
    parser.add_argument('--work-dir', type=Path, default=ROOT/'runs/final')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent candidate processes, each with four local starts.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--slurm-steps', action='store_true')
    parser.add_argument('--cpus-per-worker', type=int, default=8)
    parser.add_argument('--memory-per-worker', help='Slurm step memory, for example 48G.')
    args = parser.parse_args()
    if args.workers < 1 or args.cpus_per_worker < 1:
        parser.error('Worker and CPU counts must be positive.')
    if args.action == 'list':
        for name, spec in cases().items():
            print(f'{name:16} {len(spec["betas"])*len(spec["ranks"]):3} cells  {spec["description"]}')
        return
    if args.case is None:
        parser.error('Choose a case.')
    spec = cases()[args.case]
    work = checked_output(args.work_dir)
    env = environment(spec, work)
    output = work/args.case
    common = dict(env=env, dry_run=args.dry_run, slurm_steps=args.slurm_steps,
                  cpus=args.cpus_per_worker, memory=args.memory_per_worker)
    def call(action, cell=None, strategy=None):
        cmd = command(spec, action, output, cell, strategy)
        label = action
        if cell is not None:
            label += f'_b{cell[0]:02d}_m{spec["ranks"][cell[1]]}'
        if strategy:
            label += '_'+strategy
        execute(cmd, log=output/'logs'/(label+'.log'), **common)
    if args.action in ('status', 'aggregate'):
        cmd = command(spec, args.action, output)
        execute(cmd, **common)
        return
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(schema=2, case=args.case, code_fingerprint=code_fingerprint(),
                    runtime=runtime_versions(), case_settings=spec,
                    note='Final model implementation. Historical saved results are separate.')
    identity_path = output/'reproduction_identity.json'
    if identity_path.exists() and load_json(identity_path) != identity:
        raise ValueError('Run settings changed. Choose a new work directory.')
    if not args.dry_run:
        identity_path.write_text(json.dumps(identity, indent=2)+'\n', encoding='utf-8')
    for wave, cells in enumerate(plan(spec)):
        tasks = [(cell, strategy) for cell in cells for index, strategy in enumerate(STRATEGIES)
                 if index == 0 or (index == 1 and cell[0]) or (index == 2 and cell[1])]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(call, 'run-candidate', cell, strategy) for cell, strategy in tasks]
            for future in futures:
                future.result()
        for cell in cells:
            call('finalize-cell', cell)
        verb = 'planned' if args.dry_run else 'completed'
        print(f'{args.case}: {verb} dependency wave {wave+1}', flush=True)
    call('aggregate')


if __name__ == '__main__':
    main()
