"""Verify the new BKC spectral/thermal-reference cutoff check and file hashes.

Run python verify_bundle.py. Use --write-manifest after intentional regeneration.
NumPy is sufficient. No saved circuit or quantum-state preparation is implied.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from assemble_data import BASE,CUTOFFS,hamiltonian,free,sha,save

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--write-manifest',action='store_true')
    args=p.parse_args(); meta=json.loads((BASE/'data/analysis.json').read_text())
    assert sha(BASE/'data/cutoff_curves.npz')==meta['arrays_sha256']
    with np.load(BASE/'data/cutoff_curves.npz',allow_pickle=False) as a:
        for slug,c in meta['cases'].items():
            u=c['case']['interaction_U_over_J']; beta=a[f'{slug}__beta_J']
            for d in CUTOFFS:
                e=a[f'{slug}__D{d}_energies']
                assert len(e)==d**3//2 and np.all(np.diff(e)>=-1e-12)
                if d in (6,14):assert np.max(np.abs(e-np.linalg.eigvalsh(hamiltonian(d,u))))<2e-10
                if d==6:assert np.max(np.abs(e-c['spectrum_D6']))<2e-10
                calculated=np.array([free(e,float(b)) for b in beta])
                assert np.max(np.abs(calculated-a[f'{slug}__D{d}_F']))<1e-12
            for d in CUTOFFS[:-1]:
                delta=np.abs(a[f'{slug}__D{d}_F']-a[f'{slug}__D{d+2}_F'])
                assert np.max(np.abs(delta-a[f'{slug}__D{d}_D{d+2}_delta_F']))<1e-12
    for name in ('bkc_thermal_cutoff_checks','bkc_thermal_cutoff_differences'):
        raw=(BASE/f'pdf/{name}.pdf').read_bytes()
        assert raw.startswith(b'%PDF') and b'%%EOF' in raw[-100:]
    files=sorted([*BASE.glob('*.py'),*(p for p in (BASE/'data').iterdir()
                 if p.is_file() and p.name!='MANIFEST.json'),*BASE.glob('pdf/*.pdf')])
    inventory={p.relative_to(BASE).as_posix():sha(p) for p in files}; path=BASE/'data/MANIFEST.json'
    if args.write_manifest:save(path,dict(schema='cv-tepid-bkc-cutoff-bundle-v1',files=inventory))
    else:assert json.loads(path.read_text())['files']==inventory,'Bundle hash mismatch'
    print(f'Validated both cases, all five cutoffs, matched-temperature curves and {len(files)} file hashes.')

if __name__=='__main__':main()
