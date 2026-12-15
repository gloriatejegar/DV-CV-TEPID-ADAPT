#!/usr/bin/env python3
"""Rebuild or verify saved paper results in a separate working copy."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

from run import ROOT, cases, checked_output, environment, load_json


def verify_saved_results():
    total = passed = 0
    for name, spec in cases().items():
        if spec['model'] == 'pf_rank_scan' or spec.get('dataset') == 'manuscript':
            continue
        data = load_json(ROOT/'paper_data_and_plots'/spec['reference_export'])
        rows = data['selected_cells']
        assert len(rows) == len(spec['betas'])*len(spec['ranks'])
        total += len(rows)
        passed += sum(bool(row['met_target']) for row in rows)
    assert (total,passed) == (276,275)
    for cutoff in (16,32):
        data = load_json(ROOT/f'paper_data_and_plots/PF/manuscript_scan/data/pf_d{cutoff}.json')
        assert len(data['selected_cells']) == 24 and all(row['met_target'] for row in data['selected_cells'])
        assert max(row['num_native_gates'] for row in data['selected_cells']) == {16:753,32:1031}[cutoff]
    print('Saved result grids checked. Main scans: 275/276 targets met.', flush=True)


def stage_manuscript_scripts(destination):
    # Reuse the supplied plotting/replay code with the older paper inputs.
    # Shared scripts are copied only into the generated working directory.
    for folder, provider, names in (
        ('PF/manuscript_scan','PF/Section V',('plot_four_panels.py','plot_state_accuracy.py')),
        ('PF/manuscript_correlations','PF/Electronic dipole autocorrelation',
         ('plot_correlations.py','verify_exports.py','exact_spectral.py'))):
        for name in names:
            shutil.copyfile(destination/provider/name,destination/folder/name)


def verify_jch_bundle(destination):
    folder = destination/'JCH'
    inventory = load_json(folder/'file_manifest.json')
    for name, entry in inventory['files'].items():
        path = folder/name
        assert path.is_file() and path.stat().st_size == entry['bytes'], name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], name
    assert inventory['source_revision'] == '66af6ffa4f52939cbbc335bd6148faa8e264b02f'
    print(f"JCH: {len(inventory['files'])} bundled file hashes verified.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('verify', 'plots', 'correlations', 'cutoffs'))
    p.add_argument('--work-dir', type=Path, default=ROOT/'runs/reproduction')
    p.add_argument('--no-tex', action='store_true', help='Use Matplotlib fonts for preview plots.')
    args = p.parse_args()
    verify_saved_results()
    work = checked_output(args.work_dir)
    destination = work/'paper_data_and_plots'
    shutil.copytree(ROOT/'paper_data_and_plots', destination, dirs_exist_ok=True)
    stage_manuscript_scripts(destination)
    env = environment({}, work)
    env['MPLCONFIGDIR'] = str(work/'_cache/matplotlib')
    def call(folder, script, *arguments):
        folder = destination/folder
        print(f'{folder.relative_to(work)}/{script}', flush=True)
        subprocess.run([sys.executable, str(folder/script), *map(str,arguments)], cwd=folder, env=env, check=True)
    # Keep every PF table bound to its own frozen complex correlation samples.
    table_flags = [] if args.action == 'plots' else ['--check']
    call('PF', 'reproduce_correlation_table.py', '--all', *table_flags)
    if args.action == 'verify':
        verify_jch_bundle(destination)
        saved_jch = {p.name:load_json(p) for p in (destination/'JCH/data').glob('*.json')}
        call('JCH','assemble_data.py')
        for name, original in saved_jch.items():
            assert load_json(destination/'JCH/data'/name) == original, name
        call('JCH','validate_results.py')
        for folder, script in (
            ('PF/Section V','verify_bundle.py'),
            ('BH/Density and current autocorrelations','verify_exports.py'),
            ('PF/Electronic dipole autocorrelation','verify_exports.py'),
            ('PF/manuscript_correlations','verify_exports.py'),
            ('BKC+Kerr/Cutoff checks','verify_bundle.py'),
            ('PF/Cutoff and resource checks','verify_bundle.py')):
            call(folder,script)
        call('PF/rank_scan','verify_results.py', destination/'PF/rank_scan/data/plotted_results.json',
             work/'rank_scan_audit.json')
        call('JCH/gate_composition','analyze_gate_composition.py',
             '--source-root', destination/'JCH/source_results')
        call('BKC+Kerr','analyze_gate_composition.py')
        call('circuit_resources','reproduce_table.py','--check-sources',
             '--source-root',destination,'--output-dir',work/'circuit_resources')
    elif args.action == 'plots':
        flags = ['--no-tex'] if args.no_tex else []
        for folder in ('BH','BKC+Kerr','JCH','PF/Section V','PF/manuscript_scan'):
            call(folder,'plot_four_panels.py',*flags)
            call(folder,'plot_state_accuracy.py',*flags)
            call(folder,'plot_state_accuracy.py','--single-panels',*flags)
        for folder, selected in (
            ('BH',('bh_lambda_m3','bh_lambda_p3')),
            ('BKC+Kerr',('bkc_kerr_um05','bkc_kerr_um10')),
            ('JCH',('jch_j05_d0','jch_j15_d2')),
            ('PF/Section V',('pf_d16','pf_d32')),
            ('PF/manuscript_scan',('pf_d16','pf_d32'))):
            for case in selected:
                call(folder,'plot_four_panels.py','--free-energy-only','--case',case,*flags)
        for folder in ('BH/Density and current autocorrelations','PF/Electronic dipole autocorrelation',
                       'BKC+Kerr/Cutoff checks','PF/Cutoff and resource checks'):
            script = 'plot_correlations.py' if 'autocorrelation' in folder else 'plot_results.py'
            call(folder,script,*flags)
        call('BKC+Kerr/Cutoff checks','plot_results.py','--differences-only',*flags)
        for flag in ('--cutoff-only','--differences-only','--thermal-differences-only'):
            call('PF/Cutoff and resource checks','plot_results.py',flag,*flags)
        for kind in ('real','imaginary','errors'):
            call('PF/Electronic dipole autocorrelation','plot_correlations.py','--kind',kind,*flags)
        call('PF/Electronic dipole autocorrelation','plot_correlations.py','--split-panels',*flags)
        call('PF/manuscript_correlations','plot_correlations.py',*flags)
        call('PF/manuscript_correlations','plot_correlations.py','--split-panels',*flags)
        if args.no_tex:
            print('The archived rank-scan plot requires LaTeX. Its supplied PDF is included.')
        else:
            call('PF/rank_scan','plot_results.py',destination/'PF/rank_scan/data/plotted_results.json',
                 '--output',work/'rank_scan_plots')
    elif args.action == 'correlations':
        call('BH/Density and current autocorrelations','compute_correlations.py')
        call('BH/Density and current autocorrelations','verify_exports.py','--write-manifest')
        # PF includes the frozen states at D=32,48,64; this replays all complex curves.
        call('PF/Electronic dipole autocorrelation','verify_exports.py')
        call('PF/manuscript_correlations','verify_exports.py')
    elif args.action == 'cutoffs':
        for folder in ('BKC+Kerr/Cutoff checks','PF/Cutoff and resource checks'):
            call(folder,'assemble_data.py')
            call(folder,'verify_bundle.py','--write-manifest')
    print(f'Results: {work}')


if __name__ == '__main__':
    main()
