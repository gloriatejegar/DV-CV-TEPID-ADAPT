"""PF appendix post-processing, not optimization.

Ordinary reproduction: python assemble_data.py; python plot_results.py.
Needs NumPy/SciPy; no JAX, repository or cluster is needed once data/inputs.json
is present. Advanced --export-inputs reads the immutable original run archive.
All differences compare matched Hamiltonians/temperatures or explicitly frozen
circuits; cutoff comparisons never compare independently optimized states.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

sys.dont_write_bytecode=True
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.linalg import expm

BASE=Path(__file__).resolve().parent
ROOT=Path('C:/Users/TESTER/Documents/CV_TEPID_ADAPT')
DEFAULT_SOURCE=ROOT/'output/pdf/pf_results_refresh_20261112/source'
REV='c8835ed123d15da8f672cf04845dcb782984ca06'
EXPECTED={16:'cfedf2430b71446c54a57276e55629c481777815e938eb3e362207c7f5dc9716',
          32:'b148ce46cb11a638e25027b79a5a5d15e91ce6faa80e192c3808686b5396bffc'}
JOBS={16:61060195,32:61060196}
ELECTRONIC=('fermionic_double_excitation','fermionic_Givens','qubit_Z')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(test,message):
    if not test: raise ValueError(message)
def near(a,b,tol=2e-10):
    residual=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    require(residual<=tol,f'Numerical mismatch {residual:g} > {tol:g}')
    return residual

def export_inputs(source):
    file=source/'verified_source/scripts/tepid_pauli_fierz.py'
    manifest=json.loads((source/'source_manifest.json').read_text())
    require(manifest['revision']==REV and manifest['files']['scripts/tepid_pauli_fierz.py']==sha(file),
            'Frozen PF source hash mismatch')
    # Execute ONLY archived finite-matrix definitions, not JAX/optimizer imports.
    names={'H1','ENUC','DIPOLE','PF_GATE_COSTS','PF_NATIVE_BREAKDOWN',
           'PF_RESCUE_NAMES','PF_NATIVE_COST_CONVENTION'}
    functions={'fermion_annihilators','electronic_operators','pauli_fierz_model',
               'pf_generators','symmetry_operators','native_compilation'}
    tree=ast.parse(file.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions
           or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    namespace=dict(np=np,product=product,lru_cache=lru_cache)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),namespace)
    op=namespace['electronic_operators']()
    model={name:op[name].tolist() for name in ('electronic','dipole','dipole_square','T','P','Nu','s2','inversion')}
    model.update(coupling=.25,omega=1.,source_revision=REV,source_sha256=sha(file),
        costs=namespace['PF_GATE_COSTS'],native_breakdown=namespace['PF_NATIVE_BREAKDOWN'],
        rescue=list(namespace['PF_RESCUE_NAMES']),
        native_cost_convention=namespace['PF_NATIVE_COST_CONVENTION'])
    compilation_residual=0.
    for name,cost in model['costs'].items():
        g=namespace['pf_generators'](6)[name]
        near(g+g.conj().T,0.,1e-12)
        for sym in namespace['symmetry_operators'](6).values(): near(g@sym-sym@g,0.,1e-12)
        sequence=namespace['native_compilation'](name,.173,6)
        require(len(sequence)==cost,'Native cost/decomposition mismatch')
        u=np.eye(24,dtype=complex)
        for primitive in sequence: u=primitive@u
        compilation_residual=max(compilation_residual,near(u,expm(.173*g),2e-12))
    scans={}
    for d in (16,32):
        path=source/f'results/pf_d{d}/selected_records.json'
        require(sha(path)==EXPECTED[d],'Original selected-record hash mismatch')
        raw=json.loads(path.read_text())
        require(raw['complete'] and raw['identity']['source_revision']==REV,'Wrong scan identity')
        require(raw['identity']['gate_native_costs']==model['costs']
                and raw['identity']['native_resource_breakdown']==model['native_breakdown'],
                'Saved and committed resource conventions differ')
        compact=[]
        for w in raw['winners']:
            compact.append({k:w[k] for k in ('beta','m','c_indices','selected_gates','theta_params','mu',
                'energy','entropy','free_energy','exact_rank_m_free_energy','exact_free_energy','num_adapt_gates')}
                |dict(rank_fidelity=w['diagnostics']['rank_gibbs_fidelity'],
                      native_resources=w['diagnostics']['native_resource_counts']))
        scans[str(d)]=dict(D=d,job_id=JOBS[d],
            betas=raw['identity']['betas'],spectrum=raw['eigenvalues'],winners=compact,
            source_sha256=EXPECTED[d])
    save(BASE/'data/inputs.json',dict(model=model,scans=scans,
         native_compilation_max_residual=compilation_residual))
    print('Exported compact frozen inputs; native decompositions/symmetries verified.',flush=True)

def matrices(model,d):
    a=np.diag(np.sqrt(np.arange(1,d)),1)
    n=np.diag(np.arange(d)); i=np.eye(d); e=np.eye(4)
    op={k:np.asarray(model[k]) for k in ('electronic','dipole','dipole_square','T','P','Nu','s2','inversion')}
    h=np.kron(op['electronic']+.5*model['coupling']**2*op['dipole_square'],i)
    h=h+model['omega']*np.kron(e,n)-model['coupling']*np.sqrt(model['omega']/2)*np.kron(op['dipole'],a+a.T)
    t,p=op['T'],op['P']
    generators=dict(PFPY=np.kron(p-p.T,i),PFPX=-1j*np.kron(p+p.T,i),
        PFNU=-1j*np.kron(op['Nu'],i),PFN=-1j*np.kron(e,n),PFK=-1j*np.kron(e,n@n),
        PFSY=.5*np.kron(e,a@a-a.T@a.T),PFBQ=np.kron(t+t.T,a.T-a),
        PFAQ=np.kron(t-t.T,a+a.T))
    return h,generators

def thermal(levels,beta,rank=None):
    retained=levels if rank is None else levels[:rank]
    w=np.exp(-beta*(retained-levels[0])); z=w.sum(); p=w/z
    energy=float(p@retained)
    return dict(F=float(levels[0]-np.log(z)/beta),E=energy,
                S=float(-np.sum(p[p>0]*np.log(p[p>0]))))

def prepare(row,source_d,d,spectra):
    refs=[(int(k)//source_d)*d+int(k)%source_d for k in row['c_indices']]
    states=np.eye(4*d,dtype=complex)[:,refs]
    for (name,modes,count),theta in zip(row['selected_gates'],row['theta_params'],strict=True):
        require(modes==[0] and count==1,'Unexpected pool gate shape')
        values,vectors=spectra[name]
        states=vectors@(np.exp(-1j*theta*values)[:,None]*(vectors.conj().T@states))
    gram=near(states.conj().T@states,np.eye(row['m']),5e-11)
    mu=np.asarray(row['mu']); near(mu.sum(),1.,1e-13)
    require(np.all(mu>=0),'Negative saved probability')
    return states,mu,gram

def derive():
    raw=json.loads((BASE/'data/inputs.json').read_text()); model=raw['model']
    cutoffs=(16,32,48,64,96,128,160)
    energies={}; hamiltonians={}; gate_spectra={}
    for d in cutoffs:
        h,g=matrices(model,d); near(h,h.conj().T,1e-13)
        energies[d]=np.linalg.eigvalsh(h)
        if d in (16,32,48,64):
            hamiltonians[d]=h
            gate_spectra[d]={name:np.linalg.eigh(1j*gen) for name,gen in g.items()}
    common_min=raw['scans']['32']['betas'][0]
    common_max=raw['scans']['32']['betas'][-1]
    beta=np.unique(np.r_[np.geomspace(common_min,common_max,401),
        [b for scan in raw['scans'].values() for b in scan['betas'] if b>=common_min]])
    arrays=dict(beta_Eh=beta)
    for d in cutoffs:
        values=[thermal(energies[d],float(b)) for b in beta]
        for q in ('F','E','S'): arrays[f'D{d}_{q}']=np.array([v[q] for v in values])
    cases={}; budgets=[]; lifts=[]; resources=[]; saved_residual=0.; gram_max=0.
    for d in (16,32):
        scan=raw['scans'][str(d)]
        near(energies[d],scan['spectrum'],2e-11)
        cells=[]
        for row in sorted(scan['winners'],key=lambda w:(w['beta'],w['m'])):
            b,m=row['beta'],row['m']; fg=thermal(energies[d],b); fm=thermal(energies[d],b,m)
            trunc=fm['F']-fg['F']; gap=row['free_energy']-fm['F']
            near(fm['F'],row['exact_rank_m_free_energy']); near(fg['F'],row['exact_free_energy'])
            require(gap<=max(.01*max(0.,trunc),1e-10),'Reported winner fails rank target')
            omitted=float(-np.expm1(-b*trunc))
            infid=1-row['rank_fidelity']
            budget=dict(D=d,beta_Eh=b,m=m,delta_F_opt_Eh=gap,delta_F_trunc_Eh=trunc,
                omitted_probability=omitted,rank_infidelity=infid,
                free_energy_ratio=gap/trunc,infidelity_ratio=infid/omitted)
            budgets.append(budget)
            native={}
            for name,_,_ in row['selected_gates']:
                for component,count in model['native_breakdown'][name].items():
                    native[component]=native.get(component,0)+count
            require(native==row['native_resources'],'Saved native breakdown mismatch')
            require(sum(native.values())==row['num_adapt_gates'],'Saved native count mismatch')
            resource=dict(D=d,beta_Eh=b,m=m,electronic=sum(native.get(k,0) for k in ELECTRONIC),
                mode=sum(v for k,v in native.items() if k.startswith('mode_')),
                CD_Z=native.get('qubit_mode_CD_Z',0),total=row['num_adapt_gates'])
            require(resource['electronic']+resource['mode']+resource['CD_Z']==resource['total'],'Unknown native class')
            resources.append(resource)
            fvalues={}
            for target in ((16,32,48,64) if d==16 else (32,48,64)):
                states,mu,gram=prepare(row,d,target,gate_spectra[target]); gram_max=max(gram_max,gram)
                e=float(np.einsum('ij,ij->j',states.conj(),hamiltonians[target]@states).real@mu)
                s=float(-np.sum(mu[mu>0]*np.log(mu[mu>0])))
                f=e-s/b; fvalues[target]=f
                if target==d:
                    saved_residual=max(saved_residual,near(f,row['free_energy']),near(e,row['energy']),near(s,row['entropy']))
            change=abs(fvalues[64]-fvalues[d])
            lift=dict(D=d,target_D=64,beta_Eh=b,m=m,source_F_Eh=fvalues[d],lifted_F_Eh=fvalues[64],
                abs_delta_F_Eh=change,entropy_change=0.,
                first_lift_delta_F_Eh=abs(fvalues[32 if d==16 else 48]-fvalues[d]),
                D48_D64_delta_F_Eh=abs(fvalues[48]-fvalues[64]))
            lifts.append(lift); cells.append(dict(budget=budget,resource=resource,lift=lift))
            print(f'D={d}, beta={b:.4f}, m={m}: frozen lift |dF|={change:.3g}',flush=True)
        cases[str(d)]=dict(D=d,job_id=scan['job_id'],betas=scan['betas'],cells=cells)
    summary=dict(source_revision=REV,matched_warm_beta_Eh=common_min,cold_beta_Eh=common_max,
        low9_energy_difference_Eh=float(np.max(np.abs(np.asarray(raw['scans']['16']['spectrum'])[:9]-np.asarray(raw['scans']['32']['spectrum'])[:9]))),
        warm_D16_D32_delta_F_Eh=float(abs(arrays['D16_F'][0]-arrays['D32_F'][0])),
        cold_D16_D32_delta_F_Eh=float(abs(arrays['D16_F'][-1]-arrays['D32_F'][-1])),
        max_D128_D160_delta_F_Eh=float(np.max(np.abs(arrays['D128_F']-arrays['D160_F']))),
        max_same_circuit_delta_F_Eh=max(x['abs_delta_F_Eh'] for x in lifts),
        max_lifted_D48_D64_delta_F_Eh=max(x['D48_D64_delta_F_Eh'] for x in lifts),
        reconstruction_max_abs_residual=saved_residual,gram_max=gram_max,
        max_free_energy_ratio=max(x['free_energy_ratio'] for x in budgets),
        max_infidelity_ratio=max(x['infidelity_ratio'] for x in budgets),
        native_compilation_max_residual=raw['native_compilation_max_residual'])
    for d in (16,32,48,64):
        summary[f'warm_D{d}_D128_delta_F_Eh']=float(abs(arrays[f'D{d}_F'][0]-arrays['D128_F'][0]))
    summary['cold_native_breakdown']=[r for r in resources if r['m']==9 and r['beta_Eh']==common_max]
    save(BASE/'data/analysis.json',dict(schema='cv-tepid-pf-appendix-v2-cdz',model=model,cases=cases,summary=summary))
    np.savez_compressed(BASE/'data/exact_cutoff_curves.npz',**arrays)
    for name,rows in (('preparation_budgets',budgets),('frozen_circuit_lifts',lifts),('native_resources',resources)):
        with (BASE/f'data/{name}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-inputs',action='store_true',help='One-time import from immutable original records.')
    parser.add_argument('--source-root',type=Path,default=DEFAULT_SOURCE)
    args=parser.parse_args(); (BASE/'data').mkdir(exist_ok=True)
    if args.export_inputs: export_inputs(args.source_root)
    derive()

if __name__=='__main__': main()
