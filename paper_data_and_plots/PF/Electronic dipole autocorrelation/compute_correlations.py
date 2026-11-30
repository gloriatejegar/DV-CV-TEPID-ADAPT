"""Held-out PF dipole audit of frozen reported circuits, never optimization.

Reconstruct from the source revision that produced the selected records.
Export matrices, branch vectors, saved probabilities, raw complex curves and
checks so subsequent propagation/plotting need neither JAX nor a repository.

Advanced reconstruction requires the immutable run source and original
selected_records.json. Use --source-root and --records to override the
archived Windows defaults. The source manifest must be in the parent of
--source-root. Ordinary reproduction needs only plot_correlations.py and
verify_exports.py, not this advanced reconstruction path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True

os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp

BASE = Path(__file__).resolve().parent
WORKSPACE = Path('C:/Users/TESTER/Documents/CV_TEPID_ADAPT')
ARCHIVE = WORKSPACE/'output/pdf/pf_results_refresh_20261112/source'
DEFAULT_SOURCE = ARCHIVE/'verified_source'
DEFAULT_RECORDS = ARCHIVE/'results/pf_d32/selected_records.json'
REVISION = 'c8835ed123d15da8f672cf04845dcb782984ca06'
JOB_ID = 61060196
RECORD_HASH = 'b148ce46cb11a638e25027b79a5a5d15e91ce6faa80e192c3808686b5396bffc'
SCHEMA = 'cv-tepid.pf-held-out-dipole-correlations.v2-cdz'


def require(test, message):
    if not test:
        raise ValueError(message)


def close(actual, expected, tol=2e-10):
    delta = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
    require(delta <= tol, f'Audit mismatch {delta:g} > {tol:g}')
    return delta


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct(row, source_cutoff, cutoff):
    """Independent NumPy action of the saved finite-generator gate sequence."""
    refs = [divmod(int(i),source_cutoff) for i in row['c_indices']]
    indices = [e*cutoff+n for e,n in refs]
    require(max(n for _,n in refs)<cutoff, 'Reference does not fit lifted cutoff')
    states = np.eye(4*cutoff,dtype=complex)[:,indices]
    gates = row['selected_gates']
    theta = np.asarray(row['theta_params'],dtype=float)
    require(theta.shape == (len(gates),) and np.isfinite(theta).all(), 'Bad gate parameters')
    for k, ((name, modes, count), angle) in enumerate(zip(gates,theta)):
        require(modes == [0] and count == 1, 'Unexpected PF gate shape')
        if cutoff == source_cutoff:
            saved = row['selected_gate_parameters'][k]
            require(saved['gate']==name and saved['params']==[float(angle)], 'Per-gate saved angle mismatch')
        values,vectors = generator_spectra(cutoff)[name]
        states = vectors @ (np.exp(-1j*angle*values)[:,None]*(vectors.conj().T@states))
    # Do not repair or renormalize the reconstructed columns.
    gram = close(states.conj().T@states,np.eye(row['m']),tol=3e-11)
    mu = np.asarray(row['mu'],dtype=float)
    require(mu.shape == (row['m'],) and np.all(mu>=0), 'Bad saved probabilities')
    close(mu.sum(),1.,tol=1e-13)
    return states,mu,gram


@lru_cache(maxsize=8)
def generator_spectra(cutoff):
    return {k:np.linalg.eigh(1j*g) for k,g in pf.pf_generators(cutoff).items()}


def shared_state_check(row,states):
    from tepid_ho_ansatz import apply_circuit_to_state_ensemble,pool_tuples_to_specs,mu_from_weight_parameters
    close(np.asarray(mu_from_weight_parameters(np.asarray(row['weight_params']),row['weight_mode'])),
          row['mu'],tol=2e-14)
    pf.pf_gate_pool()
    initial = np.eye(128,dtype=complex)[:,row['c_indices']]
    shared = np.asarray(apply_circuit_to_state_ensemble(initial,
        pool_tuples_to_specs(row['selected_gates'],1),np.asarray(row['theta_params']),128,1,
        global_gate_builders=pf.pf_global_gate_builders(32)))
    return close(states,shared,tol=2e-11)


def gibbs(e,beta,rank=None):
    logs = -beta*(e-e[0])
    p = np.zeros(len(e))
    stop = len(e) if rank is None else rank
    p[:stop] = np.exp(logs[:stop]-logsumexp(logs[:stop]))
    f = float(e[0]-logsumexp(logs[:stop])/beta)
    return p,f


def analyze(row,cutoff,tau,*,validate_shared=False):
    h,_ = pf.pauli_fierz_model(cutoff,.25,1.)
    x = np.kron(pf.electronic_operators()['dipole'],np.eye(cutoff))
    helper = ExactSpectralCorrelator.from_matrices(h,x)
    e,u = helper.energies,helper.eigenvectors
    states,mu,gram = reconstruct(row,32,cutoff)
    rho_v = density_from_ensemble(states,mu)
    beta,rank = row['beta'],row['m']
    full_p,fg = gibbs(e,beta)
    rank_p,fm = gibbs(e,beta,rank)
    rho_m,rho_g = (density_from_ensemble(u,p) for p in (rank_p,full_p))
    ev = float(np.trace(rho_v@h).real)
    positive = mu>0
    entropy = float(-np.sum(mu[positive]*np.log(mu[positive])))
    fv = ev-entropy/beta
    metadata = dict(D=cutoff,beta_Eh=beta,rank=rank,source_D=32,job_id=JOB_ID,
        source_revision=REVISION,selected_native_gates=row['num_adapt_gates'],
        logical_pool_operations=len(row['selected_gates']),strategy=row['strategy'],
        original_stopping_reason=row['stopping_reason'],
        preparation='reported_D32_state' if cutoff==32 else 'same_D32_gates_and_weights_lifted_without_optimization',
        energy_Eh=ev,entropy=entropy,free_energy_Eh=fv,exact_rank_free_energy_Eh=fm,
        exact_full_free_energy_Eh=fg,delta_F_opt_Eh=fv-fm,delta_F_trunc_Eh=fm-fg,
        target_Eh=max(.01*max(0.,fm-fg),1e-10),ground_population=float(full_p[0]),
        omitted_gibbs_probability=float(1-full_p[:rank].sum()),
        nonstationarity_frobenius=float(np.linalg.norm(rho_v@h-h@rho_v)),
        mean_dipole=float(np.trace(rho_v@x).real),gram_error=gram,checks={})
    require(e[rank]-e[rank-1]>1e-8, 'Rank boundary cuts a degenerate eigenspace')
    if cutoff == 32:
        metadata['checks'].update(
            energy_saved_residual=close(ev,row['energy']),
            entropy_saved_residual=close(entropy,row['entropy']),
            free_energy_saved_residual=close(fv,row['free_energy']),
            exact_rank_saved_residual=close(fm,row['exact_rank_m_free_energy']),
            exact_full_saved_residual=close(fg,row['exact_free_energy']))
        native = sum(pf.PF_GATE_COSTS[g[0]] for g in row['selected_gates'])
        require(native==row['num_adapt_gates'], 'Selected native cost mismatch')
        require(fv-fm <= metadata['target_Eh'], 'Reconstructed reported state fails rank target')
        if validate_shared:
            metadata['checks']['shared_JAX_state_max_abs_residual'] = shared_state_check(row,states)
    sym = pf.symmetry_operators(cutoff)
    metadata['checks']['dipole_parity_anticommutator'] = close(x@sym['parity']+sym['parity']@x,0.,tol=2e-12)
    metadata['checks']['dipole_spin_commutator'] = close(x@sym['S2']-sym['S2']@x,0.,tol=2e-12)
    curves = dict(tepid=helper.correlation_from_ensemble(states,mu,tau),
        rank_exact=helper.correlation_from_diagonal_probabilities(rank_p,tau),
        full_exact=helper.correlation_from_diagonal_probabilities(full_p,tau))
    scale = float(curves['full_exact'][0].real)
    require(scale>0, 'Nonpositive exact fluctuation scale')
    metadata['equal_time_full_gibbs'] = scale
    metadata['equal_time_rank'] = float(curves['rank_exact'][0].real)
    metadata['equal_time_tepid'] = float(curves['tepid'][0].real)
    for key,rho in (('tepid',rho_v),('rank_exact',rho_m),('full_exact',rho_g)):
        close(curves[key][0],np.trace(rho@x@x),tol=1e-11)
    errors = dict(optimization=curves['tepid']-curves['rank_exact'],
        truncation=curves['rank_exact']-curves['full_exact'],total=curves['tepid']-curves['full_exact'])
    close(errors['total'],errors['optimization']+errors['truncation'],tol=1e-13)
    metadata['metrics'] = {k:correlation_error_metrics(v,scale) for k,v in errors.items()}
    trace = dict(optimization=trace_norm_hermitian(rho_v-rho_m),
        truncation=trace_norm_hermitian(rho_m-rho_g),total=trace_norm_hermitian(rho_v-rho_g))
    close(trace['truncation'],2*metadata['omitted_gibbs_probability'],tol=2e-11)
    bound_factor = float(np.linalg.norm(x,2)**2)
    metadata['trace_norm_raw_bounds'] = {k:v*bound_factor for k,v in trace.items()}
    for k in errors:
        require(np.max(np.abs(errors[k]))<=metadata['trace_norm_raw_bounds'][k]+1e-10, 'Trace norm bound violated')
    if cutoff == 32:
        refined = np.linspace(tau[0],tau[-1],2*len(tau)-1)
        v = helper.correlation_from_ensemble(states,mu,refined)
        m = helper.correlation_from_diagonal_probabilities(rank_p,refined)
        g = helper.correlation_from_diagonal_probabilities(full_p,refined)
        refined_errors = dict(optimization=v-m,truncation=m-g,total=v-g)
        metadata['refined_metrics'] = {k:correlation_error_metrics(d,scale) for k,d in refined_errors.items()}
        metadata['refined_max_change'] = max(abs(metadata['metrics'][k]['max_normalized']
            -metadata['refined_metrics'][k]['max_normalized']) for k in errors)
        residual = 0.
        for i in (0,len(tau)//3,len(tau)-1):
            propagator = expm(-1j*h*tau[i])
            xt = propagator.conj().T@x@propagator
            for key,rho in (('tepid',rho_v),('rank_exact',rho_m),('full_exact',rho_g)):
                residual = max(residual,float(abs(np.trace(rho@xt@x)-curves[key][i])))
        require(residual<2e-10, 'Independent dense-exponential check failed')
        metadata['checks']['independent_expm_max_abs_residual'] = residual
    arrays = {**curves,**{f'error_{k}':v for k,v in errors.items()}}
    matrices = dict(H=h,X=x,states=states,probabilities=mu,rho_m=rho_m,rho_G=rho_g)
    return metadata,arrays,matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--records',type=Path,default=DEFAULT_RECORDS)
    parser.add_argument('--skip-cutoff',action='store_true')
    args = parser.parse_args()
    require(digest(args.records)==RECORD_HASH, 'Selected-record file hash mismatch')
    sys.path.insert(0,str(args.source_root/'scripts'))
    global pf,ExactSpectralCorrelator,density_from_ensemble,correlation_error_metrics,trace_norm_hermitian
    import tepid_pauli_fierz as pf
    from thermal_correlations import (ExactSpectralCorrelator,density_from_ensemble,
        correlation_error_metrics,trace_norm_hermitian)
    source_paths = ('scripts/tepid_pauli_fierz.py','scripts/tepid_ho_ansatz.py','scripts/thermal_correlations.py')
    source_manifest = json.loads((args.source_root.parent/'source_manifest.json').read_text())
    # Manifest is also preserved in the immutable run staging; record hashes
    # independently here, rather than trusting a mutable current checkout.
    source_hashes = {p:digest(args.source_root/p) for p in source_paths}
    require(source_manifest['revision']==REVISION, 'Unexpected immutable source revision')
    require(all(source_manifest['files'][p]==v for p,v in source_hashes.items()),
            'Frozen physics/correlation source does not match the committed manifest')
    raw = json.loads(args.records.read_text())
    require(raw['identity']['source_revision']==REVISION and raw['complete'], 'Wrong or incomplete scan')
    require(raw['identity']['gate_native_costs']==pf.PF_GATE_COSTS
            and raw['identity']['gate_cost_convention']==pf.PF_NATIVE_COST_CONVENTION,
            'Saved and committed resource conventions differ')
    all_e = np.linalg.eigvalsh(pf.pauli_fierz_model(32)[0])
    close(all_e,raw['eigenvalues'],tol=2e-11)
    betas = raw['identity']['betas'][-2:]
    rows = [w for w in raw['winners'] if w['beta'] in betas]
    require(len(rows)==8, 'Expected two temperatures and four ranks')
    tau = np.linspace(0.,20.,2001)
    meta,arrays,matrices = {},dict(tau=tau),{}
    selected = []
    for bi,beta in enumerate(betas):
        for rank in (3,5,7,9):
            row = next(w for w in rows if w['beta']==beta and w['m']==rank)
            slug = f'b{bi}_m{rank}'
            print(f'Auditing {slug}: beta*Eh={beta:.8f}, Ng={row["num_adapt_gates"]}',flush=True)
            details,curves,mats = analyze(row,32,tau,validate_shared=rank==9)
            meta[slug] = details
            arrays.update({f'{slug}__{k}':v for k,v in curves.items()})
            matrices.update({f'{slug}__{k}':v for k,v in mats.items()})
            selected.append(row)
    cutoff_meta = {}
    if not args.skip_cutoff:
        for cutoff in (48,64):
            for bi,beta in enumerate(betas):
                row = next(w for w in rows if w['beta']==beta and w['m']==9)
                slug = f'D{cutoff}_b{bi}_m9'
                print(f'Cutoff audit {slug} (no optimization)',flush=True)
                details,curves,mats = analyze(row,cutoff,tau)
                original_scale = meta[f'b{bi}_m9']['equal_time_full_gibbs']
                details['relative_to_D32_full_equal_time'] = {
                    k:float(np.max(np.abs(curves[k]-arrays[f'b{bi}_m9__{k}']))/original_scale)
                    for k in ('tepid','rank_exact','full_exact')}
                cutoff_meta[slug] = details
                arrays.update({f'{slug}__{k}':v for k,v in curves.items()})
                matrices.update({f'{slug}__{k}':v for k,v in mats.items()})
    (BASE/'data').mkdir(exist_ok=True)
    np.savez_compressed(BASE/'data/correlations.npz',**arrays)
    np.savez_compressed(BASE/'data/reconstructed_states.npz',**matrices)
    dump(BASE/'data/selected_reported_states.json',dict(identity=raw['identity'],winners=selected,
        parent_file_sha256=RECORD_HASH,source_revision=REVISION,job_id=JOB_ID))
    output = dict(schema=SCHEMA,source_revision=REVISION,source_files=source_hashes,job_id=JOB_ID,
        native_cost_convention=pf.PF_NATIVE_COST_CONVENTION,
        selected_record_source_sha256=RECORD_HASH,model='H2/STO-3G PF, R=.74 Angstrom, lambda=.25, omega=1 Eh',
        observable='electronic dipole tensor photon identity',full_sector='Ne=2,Sz=0; triplet and both combined parities',
        dimension=128,photon_cutoff=32,ranks=[3,5,7,9],betas_Eh=betas,time_points=len(tau),time_interval=[0.,20.],
        time_unit='tau=t*Eh/hbar',correlation_units='(e*a0)^2',no_optimization=True,no_dephasing=True,
        cases=meta,cutoff_checks=cutoff_meta,arrays_sha256=digest(BASE/'data/correlations.npz'),
        reconstructed_states_sha256=digest(BASE/'data/reconstructed_states.npz'))
    dump(BASE/'data/correlations.json',output)
    with (BASE/'data/error_summary.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=['case','beta_Eh','m','Ng','C_G_0','error','maximum','rms','maximum_percent','rms_percent']
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for slug,details in meta.items():
            for error,metrics in details['metrics'].items():
                writer.writerow(dict(case=slug,beta_Eh=details['beta_Eh'],m=details['rank'],
                    Ng=details['selected_native_gates'],C_G_0=details['equal_time_full_gibbs'],error=error,
                    maximum=metrics['max_normalized'],rms=metrics['rms_normalized'],
                    maximum_percent=100*metrics['max_normalized'],rms_percent=100*metrics['rms_normalized']))
    with (BASE/'data/complex_curves.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','tau','C_V_real','C_V_imag','C_m_real','C_m_imag','C_G_real','C_G_imag'])
        for slug in meta:
            curves=[arrays[f'{slug}__{k}'] for k in ('tepid','rank_exact','full_exact')]
            for i,t in enumerate(tau):
                writer.writerow([slug,float(t),*[v for c in curves for v in (float(c[i].real),float(c[i].imag))]])
    print('Completed audits and saved raw complex data.',flush=True)
    for slug,details in meta.items():
        if details['rank']==9:
            print(slug,json.dumps({k:details[k] for k in ('ground_population','delta_F_opt_Eh',
                'delta_F_trunc_Eh','equal_time_full_gibbs','metrics','checks','refined_max_change')}),flush=True)
    print('Cutoff changes',json.dumps({k:v['relative_to_D32_full_equal_time'] for k,v in cutoff_meta.items()}),flush=True)


if __name__ == '__main__':
    main()
