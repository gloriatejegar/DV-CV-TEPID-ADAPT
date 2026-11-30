"""Reconstruct the two frozen BH winners and audit held-out full-sector dynamics."""
from pathlib import Path
from functools import lru_cache
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp
from exact_spectral import (ExactSpectralCorrelator, density_from_ensemble,
                            trace_norm_hermitian, correlation_error_metrics)

BASE = Path(__file__).resolve().parent

def model(lam):
    basis = [(a, b, 9-a-b) for a in range(10) for b in range(10-a)]
    index = {n: i for i, n in enumerate(basis)}
    h = np.zeros((55, 55))
    for k, n in enumerate(basis):
        h[k, k] = -lam/18 * sum(x*(x-1) for x in n)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            for dst, src in ((i, j), (j, i)):
                if n[src]:
                    target = list(n)
                    target[dst] += 1
                    target[src] -= 1
                    h[index[tuple(target)], k] -= math.sqrt((n[dst]+1)*n[src])
    assert np.allclose(h, h.T, atol=1e-14)
    return np.asarray(basis), h

def probabilities(angles):
    s, c = np.sin(angles)**2, np.cos(angles)**2
    return np.asarray([np.prod(s[:i])*(c[i] if i < len(angles) else 1.)
                       for i in range(len(angles)+1)])

class FrozenCircuit:
    """NumPy-only evaluation of unchanged complete-sector BS/K/R/CK gates."""
    def __init__(self, basis):
        self.basis = basis
        self.index = {tuple(n): i for i, n in enumerate(basis)}

    @lru_cache(None)
    def blocks(self, modes):
        a, b = modes
        spectator = next(i for i in range(3) if i not in modes)
        blocks = []
        for occupation in range(10):
            indices = np.flatnonzero(self.basis[:, spectator] == occupation)
            local = {g: k for k, g in enumerate(indices)}
            generator = np.zeros((len(indices), len(indices)), complex)
            for column, i in enumerate(indices):
                n = self.basis[i].copy()
                if n[a]:
                    coupling = np.sqrt(float(n[a]*(n[b]+1)))
                    n[a] -= 1
                    n[b] += 1
                    row = local[self.index[tuple(n)]]
                    generator[row, column] = coupling
                    generator[column, row] = -coupling
            values, vectors = np.linalg.eigh(-1j*generator)
            blocks.append((indices, values, vectors))
        return blocks

    def evaluate(self, seeds, gates, theta):
        states = np.eye(55, dtype=complex)[:, [self.index[tuple(n)] for n in seeds]]
        offset = 0
        for name, modes, count in gates:
            params = theta[offset:offset+count]
            offset += count
            assert len(params) == count
            if name in ('K', 'R', 'CK'):
                n = self.basis[:, modes[0]].astype(float)
                d = n*n if name == 'K' else n
                if name == 'CK':
                    d = n*self.basis[:, modes[1]]
                states *= np.exp(1j*params[0]*d)[:, None]
            elif name in ('BS', 'BSX', 'BSY'):
                angle = math.atan2(math.sin(params[0]), math.cos(params[0]))
                phi = params[1] if name == 'BS' else (math.pi/2 if name == 'BSX' else 0.)
                for indices, values, vectors in self.blocks(tuple(modes)):
                    n = self.basis[indices, modes[1]]
                    u = ((vectors*np.exp(1j*angle*values)) @ vectors.conj().T)
                    u *= np.exp(1j*phi*(n[:, None]-n[None, :]))
                    states[indices] = u @ states[indices]
            else:
                raise ValueError(f'Unsupported gate {name}')
            states /= np.linalg.norm(states, axis=0)
        assert offset == len(theta)
        assert np.max(np.abs(states.conj().T @ states-np.eye(len(seeds)))) < 2e-10
        return states



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observables(basis):
    lookup = {tuple(n): i for i, n in enumerate(basis)}
    hop = np.zeros((55, 55), complex)
    for col, n in enumerate(basis):
        if n[1]:
            target = n.copy(); target[0] += 1; target[1] -= 1
            hop[lookup[tuple(target)], col] = np.sqrt(float((n[0]+1)*n[1]))
    return {'imbalance': np.diag(basis[:, 0]-basis[:, 1]).astype(complex),
            'current': 1j*(hop-hop.conj().T)}


def check_gates(circuit, seeds):
    """Compare block reconstruction with independent finite-generator exponentials."""
    basis = circuit.basis
    lookup = circuit.index
    initial = np.eye(55, dtype=complex)[:, [lookup[tuple(n)] for n in seeds]]
    residual = 0.
    for modes in ((0, 1), (1, 2), (2, 0)):
        generator = np.zeros((55, 55), complex)
        a, b = modes
        for col, n in enumerate(basis):
            if n[a]:
                target = n.copy(); target[a] -= 1; target[b] += 1
                row = lookup[tuple(target)]
                generator[row, col] = math.sqrt(float(n[a]*(n[b]+1)))
                generator[col, row] = -generator[row, col]
        for name, phi in (('BS', .37), ('BSX', np.pi/2), ('BSY', 0.)):
            phase = np.exp(1j*phi*basis[:, b])
            transformed = phase[:, None]*generator*phase.conj()[None, :]
            expected = expm(.23*transformed) @ initial
            params = [.23, phi] if name == 'BS' else [.23]
            actual = circuit.evaluate(seeds, [(name, list(modes), len(params))], params)
            residual = max(residual, float(np.max(np.abs(expected-actual))))
    assert residual < 1e-12, residual
    return residual


def main():
    tau = np.linspace(0, 20, 2001)
    refined = np.linspace(0, 20, 4001)
    packed = {'tau': tau}
    states_archive = {}
    summary = dict(schema='cv-tepid.bh-thermal-correlations.v1', time_points=len(tau),
                   time_max=20, time_unit='tau=t*J/hbar',
                   correlation='Tr[rho A(t) A]; unsymmetrized; coherent initial state',
                   evolution='Complete N_B=9, N_S=3 periodic 55-state sector; no rank projection',
                   normalization='Observable-specific full-Gibbs C_G(0), shared by all three curves',
                   cases={})
    for slug in ('lambda_m3', 'lambda_p3'):
        path = BASE/f'data/{slug}_reported_state.json'
        row = json.loads(path.read_text())
        lam, beta, rank = row['lambda_BH'], row['beta_J'], row['rank']
        basis, h = model(lam)
        levels, vectors = np.linalg.eigh(h)
        evaluator = FrozenCircuit(basis)
        gate_residual = check_gates(evaluator, row['c_states'])
        states = evaluator.evaluate(row['c_states'], row['selected_gates'], row['theta_params'])
        p = np.asarray(row['mu'])
        assert np.allclose(p, probabilities(np.asarray(row['weight_params'])), atol=1e-14, rtol=0)
        assert np.array_equal(row['theta_params'], row['reported_state']['theta_params'])
        assert len(row['selected_gates']) == row['num_adapt_gates']
        assert abs(p.sum()-1) < 1e-12 and p.min() >= 0
        gram = float(np.max(np.abs(states.conj().T@states-np.eye(rank))))
        assert gram < 2e-10
        rho_v = density_from_ensemble(states, p)
        energy = float(np.trace(rho_v@h).real)
        entropy = float(-np.sum(p[p>0]*np.log(p[p>0])))
        free = energy-entropy/beta
        checks = dict(orthonormality_max_abs=gram,
                      finite_generator_expm_max_abs=gate_residual)
        for key, actual in (('energy', energy), ('entropy', entropy), ('free_energy', free)):
            checks[key+'_abs_residual'] = abs(actual-row[key])
            assert checks[key+'_abs_residual'] < 1e-9, (slug, key, actual, row[key])
        logs = -beta*(levels-levels[0])
        full_p = np.exp(logs-logsumexp(logs))
        rank_p = np.zeros(55); rank_p[:rank] = np.exp(logs[:rank]-logsumexp(logs[:rank]))
        f_full = float(levels[0]-logsumexp(logs)/beta)
        f_rank = float(levels[0]-logsumexp(logs[:rank])/beta)
        opt_gap = row['free_energy']-f_rank
        trunc_gap = f_rank-f_full
        for key, actual in (('exact_free_energy', f_full), ('exact_rank_m_free_energy', f_rank),
                            ('circuit_optimization_gap', opt_gap), ('rank_truncation_gap', trunc_gap)):
            checks[key+'_abs_residual'] = abs(actual-row[key])
            assert checks[key+'_abs_residual'] < 1e-9
        target = max(row['rank_error_stop_ratio']*max(0, trunc_gap), row['rank_error_stop_floor'])
        assert opt_gap <= target and row['stopping_reason'] == 'rank_error_below_truncation_budget'
        rho_m = density_from_ensemble(vectors, rank_p)
        rho_g = density_from_ensemble(vectors, full_p)
        densities = {'tepid': rho_v, 'rank_exact': rho_m, 'full_exact': rho_g}
        trace_errors = {'optimization': trace_norm_hermitian(rho_v-rho_m),
                        'truncation': trace_norm_hermitian(rho_m-rho_g),
                        'total': trace_norm_hermitian(rho_v-rho_g)}
        assert abs(trace_errors['truncation']-2*(1-full_p[:rank].sum())) < 1e-10
        case = dict(lambda_BH=lam, beta_J=beta, rank=rank, dimension=55,
                    num_physical_gates=row['num_adapt_gates'], winning_strategy=row['winning_strategy'],
                    stopping_reason=row['stopping_reason'], tournament_finalized=True,
                    circuit_optimization_gap=opt_gap, rank_truncation_gap=trunc_gap,
                    rank_target=target, met_target=bool(opt_gap<=target),
                    optimization_to_truncation_ratio=opt_gap/trunc_gap,
                    exact_ground_population=float(full_p[0]),
                    omitted_gibbs_probability=float(1-full_p[:rank].sum()),
                    production_source_revision=row['source_revision'],
                    original_record_sha256=row['original_record_sha256'],
                    compact_input_sha256=digest(path), checks=checks,
                    trace_norm_errors=trace_errors, observables={})
        for name, x in observables(basis).items():
            helper = ExactSpectralCorrelator.from_matrices(h, x)
            curves = {'tepid': helper.correlation_from_ensemble(states, p, tau),
                      'rank_exact': helper.correlation_from_diagonal_probabilities(rank_p, tau),
                      'full_exact': helper.correlation_from_diagonal_probabilities(full_p, tau)}
            refined_curves = {'tepid': helper.correlation_from_ensemble(states, p, refined),
                              'rank_exact': helper.correlation_from_diagonal_probabilities(rank_p, refined),
                              'full_exact': helper.correlation_from_diagonal_probabilities(full_p, refined)}
            direct_residual = 0.
            for pos in (0, len(tau)//3, len(tau)-1):
                propagator = expm(-1j*h*tau[pos])
                for kind, rho in densities.items():
                    direct = np.trace(rho@propagator.conj().T@x@propagator@x)
                    direct_residual = max(direct_residual, float(abs(direct-curves[kind][pos])))
            assert direct_residual < 1e-9
            scale = float(np.trace(rho_g@x@x).real)
            assert scale > 0
            for kind, rho in densities.items():
                assert abs(curves[kind][0]-np.trace(rho@x@x)) < 1e-10
            pairs = {'optimization': ('tepid','rank_exact'), 'truncation': ('rank_exact','full_exact'),
                     'total': ('tepid','full_exact')}
            errors = {kind: curves[a]-curves[b] for kind,(a,b) in pairs.items()}
            fine_errors = {kind: refined_curves[a]-refined_curves[b] for kind,(a,b) in pairs.items()}
            assert np.max(np.abs(errors['total']-errors['optimization']-errors['truncation'])) < 1e-12
            assert np.all(np.abs(errors['total']) <= np.abs(errors['optimization'])+np.abs(errors['truncation'])+1e-12)
            metrics = {key: correlation_error_metrics(error, scale) for key,error in errors.items()}
            fine_metrics = {key: correlation_error_metrics(error, scale) for key,error in fine_errors.items()}
            for key in pairs:
                assert fine_metrics[key]['max_raw'] <= trace_errors[key]*np.linalg.norm(x,2)**2+1e-9
            change = max(abs(metrics[key]['max_normalized']-fine_metrics[key]['max_normalized']) for key in pairs)
            case['observables'][name] = dict(equal_time_full_gibbs=scale,
                sampled_complex_error=metrics, refined_grid_complex_error=fine_metrics,
                max_normalized_error_sampling_change=change,
                independent_expm_max_abs_residual=direct_residual)
            packed.update({f'{slug}__{name}__{key}': value for key,value in curves.items()})
            packed.update({f'{slug}__{name}__error_{key}': value for key,value in errors.items()})
        summary['cases'][slug] = case
        states_archive.update({f'{slug}__{key}': value for key,value in
                               dict(H=h, states=states, probabilities=p, basis=basis,
                                    rho_m=rho_m, rho_G=rho_g).items()})
        print(slug, 'beta=', beta, 'gates=', row['num_adapt_gates'],
              'F residual=', checks['free_energy_abs_residual'], flush=True)
    np.savez_compressed(BASE/'data/correlations.npz', **packed)
    np.savez_compressed(BASE/'data/reconstructed_states.npz', **states_archive)
    summary['arrays_sha256'] = digest(BASE/'data/correlations.npz')
    summary['states_sha256'] = digest(BASE/'data/reconstructed_states.npz')
    summary['postprocessing_code_sha256'] = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    (BASE/'data/correlations.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('PASS: frozen circuit/thermodynamics, full-sector propagation, independent expm, complex errors and midpoint refinement.')


if __name__ == '__main__':
    main()
