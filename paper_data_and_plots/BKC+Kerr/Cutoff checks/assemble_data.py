"""Fresh exact BKC+Kerr regulator check for the two current cases.

Run python assemble_data.py, python plot_results.py, then python verify_bundle.py.
Requires NumPy. This does not optimize/lift a prepared circuit or claim the
largest cutoff is the infinite-dimensional answer. --export-inputs imports
the two current Desktop plotting exports once; default reproduction is local.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from itertools import product
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

BASE=Path(__file__).resolve().parent
CUTOFFS=(6,8,10,12,14)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def hamiltonian(d,u):
    basis=[n for n in product(range(d),repeat=3) if sum(n)%2==0]
    index={n:i for i,n in enumerate(basis)}
    h=np.zeros((len(basis),len(basis)))
    for col,n in enumerate(basis):
        h[col,col]=3.5*sum(n)-.5*u*sum(k*(k-1) for k in n)
        for r,s in ((0,1),(1,2),(2,0)):
            if n[s]>0 and n[r]+1<d:
                target=list(n); target[r]+=1; target[s]-=1
                row=index[tuple(target)]; value=-np.sqrt((n[r]+1)*n[s])
                h[row,col]+=value; h[col,row]+=value
            if n[r]+1<d and n[s]+1<d:
                target=list(n); target[r]+=1; target[s]+=1
                row=index[tuple(target)]; value=-.5*np.sqrt((n[r]+1)*(n[s]+1))
                h[row,col]+=value; h[col,row]+=value
    assert h.shape==(d**3//2,d**3//2) and np.array_equal(h,h.T)
    return h

def free(levels,beta,rank=None):
    retained=levels if rank is None else levels[:rank]
    return float(levels[0]-np.log(np.exp(-beta*(retained-levels[0])).sum())/beta)

def export_inputs():
    inputs={}
    for slug in ('um05','um10'):
        path=Path(f'C:/Users/TESTER/Desktop/TEPID RESULTS/BKC+Kerr/data/bkc_kerr_{slug}.json')
        raw=json.loads(path.read_text())
        c=raw['case']
        assert c['num_sites']==3 and c['periodic'] and c['local_cutoff_D']==6
        assert c['parity_sector']=='even' and c['pairing_Delta_over_J']==.5
        assert c['chemical_potential_mu_over_J']==-3.5 and c['interaction_U_over_J'] in (-.5,-1.)
        inputs[slug]=dict(case=c,betas=raw['beta_grid_J'],spectrum_D6=raw['exact_eigenvalues_J'],
            job_id=raw['job_id'],ranks=raw['ranks'],source_sha256=sha(path))
    save(BASE/'data/inputs.json',inputs)

def derive():
    inputs=json.loads((BASE/'data/inputs.json').read_text()); arrays={}; results={}
    for slug,case in inputs.items():
        u=case['case']['interaction_U_over_J']; spectra={}
        for d in CUTOFFS:
            spectra[d]=np.linalg.eigvalsh(hamiltonian(d,u))
            print(f'U/J={u}, D={d}: {len(spectra[d])} exact even-parity energies',flush=True)
        residual=float(np.max(np.abs(spectra[6]-np.asarray(case['spectrum_D6']))))
        assert residual<2e-10,('D6 does not match the production Hamiltonian',residual)
        beta=np.unique(np.r_[np.geomspace(case['betas'][0],case['betas'][-1],401),case['betas']])
        arrays[f'{slug}__beta_J']=beta
        for d in CUTOFFS:
            arrays[f'{slug}__D{d}_energies']=spectra[d]
            arrays[f'{slug}__D{d}_F']=np.array([free(spectra[d],float(b)) for b in beta])
        changes=[]
        for d in CUTOFFS[:-1]:
            delta=np.abs(arrays[f'{slug}__D{d}_F']-arrays[f'{slug}__D{d+2}_F'])
            arrays[f'{slug}__D{d}_D{d+2}_delta_F']=delta
            changes.append(dict(D=d,next_D=d+2,max_delta_F_J=float(delta.max()),
                warm_delta_F_J=float(delta[0]),cold_delta_F_J=float(delta[-1])))
        results[slug]=dict(**case,dimension_by_cutoff={str(d):len(spectra[d]) for d in CUTOFFS},
            D6_saved_spectrum_max_residual=residual,adjacent_cutoff_changes=changes,
            low7_D6_D14_energy_max_change_J=float(np.max(np.abs(spectra[6][:7]-spectra[14][:7]))),
            cold_D6_D14_delta_F_J=float(abs(arrays[f'{slug}__D6_F'][-1]-arrays[f'{slug}__D14_F'][-1])),
            warm_D6_D14_delta_F_J=float(abs(arrays[f'{slug}__D6_F'][0]-arrays[f'{slug}__D14_F'][0])))
    np.savez_compressed(BASE/'data/cutoff_curves.npz',**arrays)
    save(BASE/'data/analysis.json',dict(schema='cv-tepid-bkc-exact-cutoff-v1',
        scope='Exact spectra and full even-sector Gibbs free energies only; no circuit extrapolation',
        cutoffs=list(CUTOFFS),cases=results,arrays_sha256=sha(BASE/'data/cutoff_curves.npz')))
    print(json.dumps(results,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--export-inputs',action='store_true')
    args=p.parse_args(); (BASE/'data').mkdir(exist_ok=True)
    if args.export_inputs: export_inputs()
    derive()

if __name__=='__main__':main()
