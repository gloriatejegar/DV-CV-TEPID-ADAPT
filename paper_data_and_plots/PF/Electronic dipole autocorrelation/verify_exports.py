"""Re-propagate all exported PF states without JAX, a repository or NERSC."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.linalg import expm
from exact_spectral import ExactSpectralCorrelator, density_from_ensemble, correlation_error_metrics

BASE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest', action='store_true',
                        help='Refresh file hashes after verifying intentional changes.')
    args = parser.parse_args()
    meta=json.loads((BASE/'data/correlations.json').read_text())
    assert sha(BASE/'data/correlations.npz')==meta['arrays_sha256']
    assert sha(BASE/'data/reconstructed_states.npz')==meta['reconstructed_states_sha256']
    assert sha(BASE/'exact_spectral.py')==meta['source_files']['scripts/thermal_correlations.py']
    maximum=0.; direct_max=0.
    with np.load(BASE/'data/correlations.npz',allow_pickle=False) as curves, \
         np.load(BASE/'data/reconstructed_states.npz',allow_pickle=False) as mats:
        tau=curves['tau']
        for slug,details in {**meta['cases'],**meta['cutoff_checks']}.items():
            h,x,states,mu,rhom,rhog=(mats[f'{slug}__{k}'] for k in
                ('H','X','states','probabilities','rho_m','rho_G'))
            assert np.max(np.abs(states.conj().T@states-np.eye(states.shape[1])))<1e-10
            helper=ExactSpectralCorrelator.from_matrices(h,x)
            v=helper.correlation_from_ensemble(states,mu,tau)
            m=helper.correlation_from_density(rhom,tau)
            g=helper.correlation_from_density(rhog,tau)
            rhos=dict(tepid=density_from_ensemble(states,mu),rank_exact=rhom,full_exact=rhog)
            for key,c in dict(tepid=v,rank_exact=m,full_exact=g).items():
                residual=float(np.max(np.abs(c-curves[f'{slug}__{key}'])))
                maximum=max(maximum,residual)
                assert residual<2e-10,(slug,key,residual)
                assert abs(c[0]-np.trace(rhos[key]@x@x))<2e-10
                # Direct finite-space exponentials do not reuse spectral weights.
                for i in (0,len(tau)//3,len(tau)-1):
                    p=expm(-1j*h*tau[i])
                    direct=np.trace(rhos[key]@p.conj().T@x@p@x)
                    direct_max=max(direct_max,float(abs(c[i]-direct)))
                    assert abs(c[i]-direct)<2e-10,(slug,key,i)
            scale=details['equal_time_full_gibbs']
            assert abs(g[0].real-scale)<2e-10
            errors=dict(optimization=v-m,truncation=m-g,total=v-g)
            assert np.max(np.abs(errors['total']-errors['optimization']-errors['truncation']))<1e-12
            assert np.all(np.abs(errors['total']) <=
                          np.abs(errors['optimization'])+np.abs(errors['truncation'])+1e-12)
            for key,error in errors.items():
                assert np.max(np.abs(error-curves[f'{slug}__error_{key}']))<2e-10
                for metric,value in correlation_error_metrics(error,scale).items():
                    assert abs(value-details['metrics'][key][metric])<2e-10
            print(f'{slug}: all complex curves and sampled metrics reproduced')
    print(f'Maximum curve residual: {maximum:.3g}; direct expm residual: {direct_max:.3g}')
    manifest_path = BASE/'data/MANIFEST.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    pdfs = sorted((BASE/'pdf').glob('*.pdf'))
    for name in ('pf_dipole_correlation.pdf', 'pf_dipole_correlation_errors.pdf',
                 'pf_dipole_cutoff_check.pdf', 'pf_thermal_correlation_complex_error.pdf'):
        assert (BASE/'pdf'/name) in pdfs, f'Missing default figure: {name}'
    for pdf in pdfs:
        raw = pdf.read_bytes()
        assert raw.startswith(b'%PDF') and b'%%EOF' in raw[-100:], pdf
    files = sorted([*BASE.glob('*.py'), *pdfs, *(p for p in (BASE/'data').iterdir()
                   if p.is_file() and p != manifest_path)])
    inventory = {p.relative_to(BASE).as_posix(): sha(p) for p in files}
    if args.write_manifest:
        manifest['source_revision'] = meta['source_revision']
        manifest['job_id'] = meta['job_id']
        manifest['files'] = inventory
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    else:
        assert inventory == manifest['files'], 'File inventory/hash mismatch'
    print(f'Verified {len(inventory)} bundle files, including {len(pdfs)} PDFs.')


if __name__=='__main__': main()
