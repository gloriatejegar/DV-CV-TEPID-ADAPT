"""Validate the portable PF appendix bundle; no optimization or source checkout.

Run python verify_bundle.py. After intentionally regenerating exports/PDFs,
run python verify_bundle.py --write-manifest to refresh data/MANIFEST.json.
Requires NumPy and SciPy. All reported frozen states are reconstructed and
their thermodynamics/native costs checked; one complete circuit is also
checked with independent dense matrix exponentials.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.linalg import expm
from assemble_data import BASE,JOBS,REV,matrices,prepare,thermal,near,sha,save

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--write-manifest',action='store_true')
    args=p.parse_args(); raw=json.loads((BASE/'data/inputs.json').read_text())
    meta=json.loads((BASE/'data/analysis.json').read_text()); model=raw['model']
    with np.load(BASE/'data/exact_cutoff_curves.npz',allow_pickle=False) as a:
        arrays={k:a[k] for k in a.files}
    maximum=0.; direct=0.; count=0
    for d in (16,32):
        h,g=matrices(model,d); e=np.linalg.eigvalsh(h)
        near(e,raw['scans'][str(d)]['spectrum'],2e-11)
        spectra={name:np.linalg.eigh(1j*gen) for name,gen in g.items()}
        for row in raw['scans'][str(d)]['winners']:
            states,mu,gram=prepare(row,d,d,spectra)
            entropy=float(-np.sum(mu[mu>0]*np.log(mu[mu>0])))
            energy=float(np.einsum('ij,ij->j',states.conj(),h@states).real@mu)
            maximum=max(maximum,near(energy,row['energy']),near(entropy,row['entropy']),
                        near(energy-entropy/row['beta'],row['free_energy']))
            fm=thermal(e,row['beta'],row['m'])['F']; fg=thermal(e,row['beta'])['F']
            assert row['free_energy']-fm<=max(.01*max(0,fm-fg),1e-10)
            assert sum(model['costs'][gate[0]] for gate in row['selected_gates'])==row['num_adapt_gates']
            count+=1
        # Direct expm, not the eigenphase implementation, for the largest circuit.
        row=max(raw['scans'][str(d)]['winners'],key=lambda r:r['num_adapt_gates'])
        direct_states=np.eye(4*d,dtype=complex)[:,row['c_indices']]
        for (name,_,_),theta in zip(row['selected_gates'],row['theta_params'],strict=True):
            direct_states=expm(theta*g[name])@direct_states
        spectral,_,_=prepare(row,d,d,spectra)
        direct=max(direct,near(direct_states,spectral,2e-10))
    for d in (16,32,48,64,128,160):
        e=np.linalg.eigvalsh(matrices(model,d)[0])
        for j in (0,len(arrays['beta_Eh'])//2,len(arrays['beta_Eh'])-1):
            for key,value in thermal(e,float(arrays['beta_Eh'][j])).items():
                near(value,arrays[f'D{d}_{key}'][j],2e-11)
    assert meta['summary']['max_free_energy_ratio']<=.01
    assert meta['summary']['max_infidelity_ratio']<1
    for r in meta['summary']['cold_native_breakdown']:
        assert r['electronic']+r['mode']+r['CD_Z']==r['total']
    expected=('pf_preparation_rank_budgets','pf_photon_cutoff_checks','pf_native_resources',
              'pf_photon_cutoff_differences_and_lifts','pf_photon_cutoff_differences')
    for name in expected:
        content=(BASE/f'pdf/{name}.pdf').read_bytes()
        assert content.startswith(b'%PDF') and b'%%EOF' in content[-100:]
    files=sorted([*BASE.glob('*.py'),*(p for p in (BASE/'data').iterdir()
                 if p.is_file() and p.name!='MANIFEST.json'),*BASE.glob('pdf/*.pdf')])
    inventory={p.relative_to(BASE).as_posix():sha(p) for p in files}
    path=BASE/'data/MANIFEST.json'
    if args.write_manifest:
        save(path,dict(schema='cv-tepid-pf-appendix-bundle-v2-cdz',
                       source_revision=REV,jobs=JOBS,files=inventory))
    else:assert json.loads(path.read_text())['files']==inventory,'Bundle hash mismatch'
    print(f'Validated {count} reported states; thermodynamic residual {maximum:.3g}, expm residual {direct:.3g}.')
    print(f'{len(files)} files match the portable manifest.')

if __name__=='__main__':main()
