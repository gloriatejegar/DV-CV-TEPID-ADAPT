"""Audit the portable BH correlation exports without an optimizer or cluster."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import expm
from compute_correlations import model, FrozenCircuit, observables
from exact_spectral import (ExactSpectralCorrelator, density_from_ensemble,
                            correlation_error_metrics)

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    paths = sorted([*BASE.glob('*.py'), *BASE.glob('*.md'),
                    *(p for p in (BASE/'data').iterdir() if p.name != 'MANIFEST.json'),
                    *BASE.glob('pdf/*.pdf')])
    return {p.relative_to(BASE).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in paths if p.is_file()}


def verify():
    meta = json.loads((BASE/'data/correlations.json').read_text())
    assert sha(BASE/'data/correlations.npz') == meta['arrays_sha256']
    assert sha(BASE/'data/reconstructed_states.npz') == meta['states_sha256']
    for name, digest in meta['postprocessing_code_sha256'].items():
        assert sha(BASE/name) == digest, name
    curve_residual, direct_residual = 0., 0.
    with np.load(BASE/'data/correlations.npz', allow_pickle=False) as curves, \
         np.load(BASE/'data/reconstructed_states.npz', allow_pickle=False) as saved:
        tau = curves['tau']
        assert np.array_equal(tau, np.linspace(0,20,2001))
        for slug, coupling in (('lambda_m3',-3),('lambda_p3',3)):
            case = meta['cases'][slug]
            path = BASE/f'data/{slug}_reported_state.json'
            row = json.loads(path.read_text())
            assert sha(path) == case['compact_input_sha256']
            assert case['met_target'] and case['tournament_finalized']
            assert row['record_kind'] == 'selected_tournament_winner'
            assert case['rank'] == 9 and case['lambda_BH'] == coupling
            basis, h = model(coupling)
            assert np.max(np.abs(h-saved[slug+'__H'])) < 1e-13
            assert np.array_equal(basis,saved[slug+'__basis'])
            states = FrozenCircuit(basis).evaluate(row['c_states'],row['selected_gates'],row['theta_params'])
            assert np.max(np.abs(states-saved[slug+'__states'])) < 1e-12
            p = np.asarray(row['mu'])
            assert np.array_equal(p,saved[slug+'__probabilities'])
            assert np.max(np.abs(states.conj().T@states-np.eye(9))) < 2e-10
            rho_v = density_from_ensemble(states,p)
            energy = float(np.trace(rho_v@h).real)
            entropy = float(-np.sum(p[p>0]*np.log(p[p>0])))
            assert abs(energy-row['energy']) < 1e-9
            assert abs(entropy-row['entropy']) < 1e-9
            assert abs(energy-entropy/row['beta_J']-row['free_energy']) < 1e-9
            rho_m, rho_g = saved[slug+'__rho_m'], saved[slug+'__rho_G']
            for name,x in observables(basis).items():
                helper = ExactSpectralCorrelator.from_matrices(h,x)
                values = dict(tepid=helper.correlation_from_ensemble(states,p,tau),
                              rank_exact=helper.correlation_from_density(rho_m,tau),
                              full_exact=helper.correlation_from_density(rho_g,tau))
                densities = dict(tepid=rho_v,rank_exact=rho_m,full_exact=rho_g)
                for kind,curve in values.items():
                    residual = float(np.max(np.abs(curve-curves[f'{slug}__{name}__{kind}'])))
                    curve_residual = max(curve_residual,residual)
                    assert residual < 2e-10
                    for pos in (0,len(tau)//3,len(tau)-1):
                        u = expm(-1j*h*tau[pos])
                        direct = np.trace(densities[kind]@u.conj().T@x@u@x)
                        direct_residual = max(direct_residual,float(abs(direct-curve[pos])))
                        assert abs(direct-curve[pos]) < 2e-10
                scale = case['observables'][name]['equal_time_full_gibbs']
                assert abs(values['full_exact'][0]-scale) < 1e-10
                errors = dict(optimization=values['tepid']-values['rank_exact'],
                              truncation=values['rank_exact']-values['full_exact'],
                              total=values['tepid']-values['full_exact'])
                assert np.max(np.abs(errors['total']-errors['optimization']-errors['truncation'])) < 1e-12
                for kind,error in errors.items():
                    assert np.max(np.abs(error-curves[f'{slug}__{name}__error_{kind}'])) < 2e-10
                    recorded = case['observables'][name]['sampled_complex_error'][kind]
                    for key,value in correlation_error_metrics(error,scale).items():
                        assert abs(value-recorded[key]) < 2e-10
            print(f'{slug}: saved circuit, thermodynamics, complex curves and errors reproduced')
    names = {f'bh_thermal_correlation_{kind}.pdf' for kind in ('real','imaginary','complex_error')}
    assert {p.name for p in (BASE/'pdf').glob('*')} == names
    for name in names:
        raw = (BASE/'pdf'/name).read_bytes()
        assert raw.startswith(b'%PDF') and b'%%EOF' in raw[-100:] and len(raw)>5000
    print(f'Maximum curve residual: {curve_residual:.3g}; independent expm residual: {direct_residual:.3g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest',action='store_true',
                        help='Refresh the bundle inventory after a validated regeneration.')
    args = parser.parse_args()
    verify()
    files = inventory()
    path = BASE/'data/MANIFEST.json'
    if args.write_manifest:
        path.write_text(json.dumps(dict(bundle='BH density and current autocorrelations; Lambda +/-3',
                                       files=files),indent=2)+'\n',encoding='utf-8')
    else:
        assert json.loads(path.read_text())['files'] == files, 'Bundle inventory differs from MANIFEST.json'
    print(f'PASS: {len(files)} delivered files match the portable bundle inventory.')


if __name__ == '__main__':
    main()
