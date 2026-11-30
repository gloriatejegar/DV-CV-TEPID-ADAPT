#!/usr/bin/env python3
"""Check a paper profile against the saved exact spectrum and beta grid."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from run import ROOT, cases, environment, load_json, materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=tuple(cases()))
    parser.add_argument('--work-dir', type=Path, default=ROOT/'runs')
    args = parser.parse_args()
    spec = cases()[args.case]
    runtime, source = materialize(spec['profile'], args.work_dir)
    os.environ.update(environment(spec, args.work_dir))
    sys.path[:0] = [str(runtime/'scripts'), str(runtime/'experiments')]
    import numpy as np
    if spec['model'] == 'bh':
        driver = importlib.import_module('bh_benchmark_5pct90_beta_grid')
        driver.configure()
        tournament = driver.tournament
        h, _ = driver.build_sector(tournament.optimizer_namespace({'seed':93000}, 5), driver.LAMBDA_BH)
        levels = np.linalg.eigvalsh(np.asarray(driver.matrix_to_dense(h)))
        betas, ranks, cap = driver.BETAS, driver.RANKS, tournament.MAX_ADAPT_GATES
        assert cap is None
    elif spec['model'] == 'bkc_kerr':
        driver = importlib.import_module('bkc_kerr_full12_m3_m5_m7_adaptive_tournament')
        driver.configure()
        tournament = driver.base.tournament
        tournament.configure_runtime_temperature_grid()
        levels, _, _ = tournament.exact_spectrum()
        betas, ranks, cap = tournament.BETAS, tournament.RANKS, tournament.MAX_ADAPT_GATES
        assert cap == 250
    else:
        driver = importlib.import_module('jch_adaptive_tournament' if spec['model'] == 'jch' else 'pf_adaptive_tournament')
        options = spec.get('arguments', [])
        if spec['model'] == 'jch':
            study = driver.Study(case=int(options[options.index('--case')+1]), max_gates=None)
        else:
            cutoff = int(options[options.index('--photon-cutoff')+1]) if options else 32
            study = driver.Study(photon_cutoff=cutoff, max_gates=None)
        h, _ = study.model()
        levels = np.linalg.eigvalsh(np.asarray(h))
        betas, ranks, cap = study.betas(), study.ranks, study.max_gates
        if spec['model'] == 'pf_rank_scan':
            ranks = spec['ranks']
            ext, _ = materialize('rank_extension', args.work_dir)
            sys.path.insert(0, str(ext/'scripts'))
            importlib.import_module('pf_reference_adaptive')
            importlib.import_module('pf_checkpoint_recovery')
        assert cap is None
        if spec['model'] != 'jch':
            from tepid_pauli_fierz import PF_GATE_COSTS, PF_RESCUE_NAMES, symmetry_operators
            expected_costs = (16,22,43) if spec['profile'] == 'pf_manuscript' else (8,14,27)
            assert (PF_GATE_COSTS['PFBQ'],PF_GATE_COSTS['PFAQ'],
                    sum(PF_GATE_COSTS[name] for name in PF_RESCUE_NAMES)) == expected_costs
            for op in symmetry_operators(study.photon_cutoff).values():
                assert np.max(np.abs(h@op-op@h)) < 2e-10
    raw = load_json(ROOT/'paper_data_and_plots'/spec['reference_export'])
    expected = raw['eigenvalues'] if spec['model'] == 'pf_rank_scan' else raw[next(k for k in raw if k.startswith('exact_eigenvalues_'))]
    np.testing.assert_allclose(levels, expected, atol=2e-10, rtol=2e-12)
    np.testing.assert_allclose(betas, spec['betas'], atol=2e-11, rtol=2e-11)
    assert list(ranks) == spec['ranks']
    shifted = levels-levels[0]
    populations = [1/np.exp(-float(b)*shifted).sum() for b in (betas[0], betas[-1])]
    np.testing.assert_allclose(populations, [.05,.90], atol=2e-10)
    print(json.dumps(dict(case=args.case, dimension=len(levels), spectrum_max_residual=float(np.max(np.abs(levels-expected))),
        beta_grid='matched', ground_populations=populations, gate_cap=cap, source=source['upstream_revision'])))


if __name__ == '__main__':
    main()
