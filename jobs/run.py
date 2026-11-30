#!/usr/bin/env python3
"""Run the paper's versioned thermal-state preparation grids."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ('fresh_start', 'adaptive_temperature_continuation', 'adaptive_rank_continuation')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    return load_json(ROOT/'jobs/cases.json')['cases']


def materialize(profile, work_root):
    """Assemble only the original files belonging to one scientific revision."""
    catalog = load_json(ROOT/'provenance/source_files.json')
    spec = catalog['rank_extension'] if profile == 'rank_extension' else catalog['profiles'][profile]
    destination = work_root/'_source'/profile
    for relative, item in spec['files'].items():
        source = ROOT/item['storage']
        if sha(source) != item['sha256']:
            raise ValueError(f'Source hash mismatch: {source}')
        target = destination/relative
        if target.exists():
            if sha(target) != item['sha256']:
                raise ValueError(f'Runtime source changed: {target}. Use a new work directory.')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Different case jobs can prepare the same profile concurrently.
            # Publish a whole file so another process never hashes a partial copy.
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(source.read_bytes())
            try:
                if target.exists() and sha(target) != item['sha256']:
                    raise ValueError(f'Runtime source changed: {target}')
                try:
                    os.replace(temporary, target)
                except PermissionError:
                    # Windows may deny replacing a file another preparer has
                    # just published and opened. Its verified whole copy suffices.
                    if not target.exists() or sha(target) != item['sha256']:
                        raise
            finally:
                temporary.unlink(missing_ok=True)
    return destination, spec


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


def command(spec, action, runtime, source, output, cell=None, strategy=None, extension=None):
    if spec['model'] == 'pf_rank_scan':
        cmd = [sys.executable, '-u', str(extension/'experiments/pf_reference_tournament.py'), action,
               '--source', str(runtime), '--output', str(output), '--cutoff', '32',
               '--eta-rank', '0.1', '--absolute-floor', '0.0001',
               '--ranks', *map(str, spec['ranks'])]
    else:
        cmd = [sys.executable, '-u', str(runtime/source['entry']), action,
               '--output-dir', str(output)]
        cmd += spec.get('arguments', [])
        if spec['model'] in ('jch', 'pf') or action in ('run-candidate', 'finalize-cell'):
            cmd += ['--source-revision', source['upstream_revision']]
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
    for protected in (ROOT/'paper_data_and_plots', ROOT/'src', ROOT/'provenance', ROOT/'jobs'):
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
    parser.add_argument('action', choices=('list', 'prepare', 'status', 'run', 'aggregate'))
    parser.add_argument('case', nargs='?', choices=tuple(cases()))
    parser.add_argument('--work-dir', type=Path, default=ROOT/'runs')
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
    runtime, source = materialize(spec['profile'], work)
    extension = materialize('rank_extension', work)[0] if spec['model'] == 'pf_rank_scan' else None
    env = environment(spec, work)
    output = work/args.case
    if args.action == 'prepare':
        print(runtime)
        return
    common = dict(env=env, dry_run=args.dry_run, slurm_steps=args.slurm_steps,
                  cpus=args.cpus_per_worker, memory=args.memory_per_worker)
    def call(action, cell=None, strategy=None):
        cmd = command(spec, action, runtime, source, output, cell, strategy, extension)
        label = action
        if cell is not None:
            label += f'_b{cell[0]:02d}_m{spec["ranks"][cell[1]]}'
        if strategy:
            label += '_'+strategy
        execute(cmd, log=output/'logs'/(label+'.log'), **common)
    if args.action in ('status', 'aggregate'):
        cmd = command(spec, args.action, runtime, source, output, extension=extension)
        execute(cmd, **common)
        return
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(case=args.case, profile=spec['profile'], upstream_revision=source['upstream_revision'],
                    extracted_sources_sha256=sha(ROOT/'provenance/source_files.json'),
                    case_settings=spec, note='New run from the extracted source. Published files are separate.')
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
