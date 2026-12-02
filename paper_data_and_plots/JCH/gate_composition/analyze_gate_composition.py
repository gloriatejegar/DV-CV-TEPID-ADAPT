#!/usr/bin/env python3
"""Count the physical pool gates in the 96 saved, selected final JCH circuits.

Default: reproduce the reports from adjacent selected_final_circuits.json.
To rebuild that frozen input, supply --source-root COLLECTED_SOURCE_RESULTS and
--portable-root JCH_FOLDER. No solver, cluster, or nonstandard library is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
REVISION = '66af6ffa4f52939cbbc335bd6148faa8e264b02f'
CASES = (
    ('jch_j05_d0', 0.5, 0.0, 62378237),
    ('jch_j15_d0', 1.5, 0.0, 62370702),
    ('jch_j05_d2', 0.5, 2.0, 62370707),
    ('jch_j15_d2', 1.5, 2.0, 62370709),
)
FAMILIES = ('JCHRX', 'JCHRY', 'JCHBSX', 'JCHBSY', 'JCHN', 'JCHZ', 'JCHK', 'JCHCK')
LABELS = {
    'JCHRX': 'Red-sideband X', 'JCHRY': 'Red-sideband Y',
    'JCHBSX': 'Beam-splitter X', 'JCHBSY': 'Beam-splitter Y',
    'JCHN': 'Bosonic number-phase rotation', 'JCHZ': 'Qubit Z rotation',
    'JCHK': 'Kerr', 'JCHCK': 'Cross-Kerr',
}
POOL = tuple(f'{family}_{site}' for family in ('JCHRX', 'JCHRY', 'JCHN', 'JCHZ', 'JCHK')
             for site in range(3)) + tuple(
    f'{family}_{a}_{b}' for family in ('JCHBSX', 'JCHBSY', 'JCHCK')
    for a, b in ((0, 1), (0, 2), (1, 2)))
RANKS = (3, 5, 7, 9)


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(name: str) -> str:
    return name.split('_', 1)[0]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def extract(source: Path, portable: Path) -> dict:
    manifest_path = source / 'provenance/jch/input_manifest.json'
    manifest = read_json(manifest_path)
    check(manifest['source_revision'] == REVISION, 'Unexpected archive revision')
    case_records, source_files = [], []
    for index, (slug, hopping, detuning, job_id) in enumerate(CASES):
        portable_path = portable / 'data' / f'{slug}.json'
        plot = read_json(portable_path)
        for entry in plot['source_files']:
            path = source / entry['path_from_source']
            check(sha256(path) == entry['sha256'], f'Input hash mismatch: {path}')
        relative = f'results/jch_case{index}/selected_records.json'
        path = source / relative
        check(sha256(path) == manifest['files'][relative]['sha256'],
              f'Archive manifest hash mismatch: {relative}')
        saved = read_json(path)
        identity = saved['identity']
        expected = dict(source_revision=REVISION, num_sites=3, total_excitation=3,
                        boson_cutoff=4, sector_dimension=38, sector_complete=True,
                        ranks=list(RANKS), g=1.0, J_over_g=hopping,
                        delta_over_g=detuning, periodic=True, initialization='raw')
        check(all(identity.get(k) == v for k, v in expected.items()),
              f'Archive identity mismatch: {slug}')
        check(saved['complete'] is True and plot['job_id'] == job_id
              and plot['source_revision'] == REVISION, f'Incomplete/different run: {slug}')
        scheduler = manifest['cases'][index]
        check(scheduler['job_id'] == job_id
              and scheduler['accounting']['state'] == 'COMPLETED'
              and scheduler['accounting']['exit_code'] == '0:0',
              f'Scheduler identity mismatch: {slug}')
        check(plot['case']['J_over_g'] == hopping
              and plot['case']['delta_over_g'] == detuning
              and plot['beta_grid_g'] == identity['betas'],
              f'Portable case mismatch: {slug}')
        plot_cells = {(p['beta_g'], p['rank']): p for p in plot['selected_cells']}
        check(len(plot_cells) == len(plot['selected_cells']) == 24,
              f'Invalid portable grid: {slug}')
        circuits = []
        for winner in saved['winners']:
            beta, rank = winner['beta'], winner['m']
            p = plot_cells[(beta, rank)]
            gates = winner['selected_gates']
            names = [g[0] for g in gates]
            check(len(gates) == winner['num_adapt_gates'] == p['num_physical_gates'],
                  f'Saved Ng mismatch: {slug}, beta={beta}, m={rank}')
            pool = winner['pool']
            check(len(pool) == 24 and {g[0] for g in pool} == set(POOL),
                  f'Unexpected gate pool: {slug}')
            check(all(g in pool and g[1:] == [[0], 1] for g in gates),
                  f'Unexpected gate encoding: {slug}')
            parameters = winner['selected_gate_parameters']
            check(len(parameters) == len(gates), f'Parameter count mismatch: {slug}')
            for gate_index, (gate, entry) in enumerate(zip(gates, parameters)):
                check(entry['index'] == gate_index and entry['gate'] == gate[0]
                      and entry['modes'] == gate[1] and entry['num_params'] == 1
                      and len(entry['params']) == 1
                      and math.isfinite(entry['params'][0]),
                      f'Gate/parameter mismatch: {slug}, gate {gate_index}')
            check(winner['strategy'] == p['strategy'] and p['met_target'] is True
                  and winner['diagnostics']['met_rank_target'] is True,
                  f'Winner mismatch: {slug}')
            circuits.append(dict(beta_g=beta, rank=rank, strategy=winner['strategy'],
                                 num_physical_gates=len(gates), met_target=True,
                                 gates=names))
        case_records.append(dict(slug=slug, J_over_g=hopping, delta_over_g=detuning,
                                 job_id=job_id, beta_grid_g=identity['betas'],
                                 circuits=sorted(circuits, key=lambda c:(c['beta_g'], c['rank']))))
        source_files.extend([
            dict(role='archived selected final circuits', path_from_source=relative,
                 sha256=sha256(path)),
            dict(role='portable plotting export', filename=portable_path.name,
                 sha256=sha256(portable_path)),
        ])
    source_files.append(dict(role='archive input manifest',
                             path_from_source='provenance/jch/input_manifest.json',
                             sha256=sha256(manifest_path)))
    return dict(schema_version='jch-selected-final-gate-names-v1',
                source_revision=REVISION, num_sites=3, total_excitation_Q=3,
                local_cutoff_D=4, ranks=list(RANKS), gate_pool=list(POOL),
                source_files=source_files, cases=case_records)


def validate(frozen: dict) -> None:
    check(frozen['source_revision'] == REVISION and frozen['gate_pool'] == list(POOL),
          'Frozen source revision or pool changed')
    check(len(frozen['cases']) == 4, 'Expected four cases')
    total_circuits = 0
    for case, (slug, hopping, detuning, job_id) in zip(frozen['cases'], CASES):
        check((case['slug'], case['J_over_g'], case['delta_over_g'], case['job_id'])
              == (slug, hopping, detuning, job_id), f'Frozen case mismatch: {slug}')
        betas = case['beta_grid_g']
        check(len(betas) == 6 and all(0 < b < c for b, c in zip(betas, betas[1:])),
              f'Invalid beta grid: {slug}')
        circuits = case['circuits']
        check(len(circuits) == 24 and {(c['beta_g'], c['rank']) for c in circuits}
              == {(b, m) for b in betas for m in RANKS}, f'Incomplete cell grid: {slug}')
        for c in circuits:
            check(c['num_physical_gates'] == len(c['gates']) > 0
                  and c['met_target'] is True and set(c['gates']) <= set(POOL),
                  f'Invalid final circuit: {slug}')
        total_circuits += len(circuits)
    check(total_circuits == 96, 'Expected 96 selected final circuits')


def summarize(circuits: list[dict]) -> dict:
    total = sum(c['num_physical_gates'] for c in circuits)
    element_counts = Counter(g for c in circuits for g in c['gates'])
    counts = Counter()
    for name, count in element_counts.items():
        counts[family(name)] += count
    check(sum(element_counts.values()) == sum(counts.values()) == total,
          'Gate counts do not reconcile to summed Ng')
    result = dict(number_of_circuits=len(circuits), total_physical_gates=total,
                  family_counts={f:counts[f] for f in FAMILIES},
                  family_percent={f:100.0*counts[f]/total for f in FAMILIES},
                  pool_member_counts={name:element_counts[name] for name in POOL},
                  pool_member_percent={name:100.0*element_counts[name]/total for name in POOL})
    check(math.isclose(sum(result['family_percent'].values()), 100.0, abs_tol=1e-12),
          'Family percentages do not sum to 100')
    return result


def build_summary(frozen: dict, input_hash: str) -> dict:
    case_summaries = []
    for case in frozen['cases']:
        circuits = case['circuits']
        endpoint = [c for c in circuits if c['beta_g'] == case['beta_grid_g'][-1]]
        case_summaries.append(dict(slug=case['slug'], J_over_g=case['J_over_g'],
            delta_over_g=case['delta_over_g'], job_id=case['job_id'],
            beta_max_g=case['beta_grid_g'][-1], all_temperatures=summarize(circuits),
            coldest_temperature=summarize(endpoint),
            by_rank={str(m):summarize([c for c in circuits if c['rank'] == m]) for m in RANKS},
            coldest_by_rank={str(m):summarize([c for c in endpoint if c['rank'] == m]) for m in RANKS},
            per_circuit=[dict(beta_g=c['beta_g'], rank=c['rank'], strategy=c['strategy'],
                              **summarize([c])) for c in circuits]))
    by_hopping = []
    for hopping in (0.5, 1.5):
        selected_cases = [c for c in frozen['cases'] if c['J_over_g'] == hopping]
        all_cells = [c for case in selected_cases for c in case['circuits']]
        endpoints = [c for case in selected_cases for c in case['circuits']
                     if c['beta_g'] == case['beta_grid_g'][-1]]
        by_hopping.append(dict(J_over_g=hopping, pooled_detunings=[0, 2],
            all_temperatures=summarize(all_cells), coldest_temperature=summarize(endpoints)))
    return dict(schema_version='jch-final-gate-composition-v1', source_revision=REVISION,
        counting_rule='100 * sum of gate occurrences / sum of final physical Ng; no angle pruning',
        input_file='selected_final_circuits.json', input_sha256=input_hash,
        gate_family_definitions=LABELS, pool_size=24, cases=case_summaries,
        pooled_by_hopping=by_hopping,
        all_cases=summarize([c for case in frozen['cases'] for c in case['circuits']]))


def table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in [headers]+rows) for i in range(len(headers))]
    def line(row):
        return ' | '.join(value.ljust(width) for value, width in zip(row, widths))
    return '\n'.join([line(headers), '-+-'.join('-'*w for w in widths)] + [line(row) for row in rows])


def render_text(summary: dict) -> str:
    cases = summary['cases']
    lines = ['JCH FINAL-CIRCUIT GATE COMPOSITION', 'Analysis date: 2 December 2026', '',
        'Saved raw JCH scans: N_S=3, Q=3, D=4, g=1, periodic boundaries,',
        'm={3,5,7,9}, six inverse temperatures per case, eta_rank=0.01.',
        f"Source revision: {REVISION}", '',
        'Coupling labels: J/g=0.5 has stronger local g relative to hopping;',
        'J/g=1.5 has stronger hopping relative to local g. g itself is fixed.',
        'Detuning is retained explicitly rather than mixed in the main comparison.', '',
        'Method: count all occurrences in the selected final circuit for every cell.',
        'Percentage = 100 * occurrences / sum of selected final physical Ng.',
        'This is gate-count-weighted, NOT an equal-weight mean of circuit percentages.',
        'Inherited and accepted rescue gates count; discarded trials, reference loading,',
        'thermal-weight parameters and continuation-only auxiliary states do not.',
        'No zero/small-angle pruning is applied. These are logical pool-gate counts,',
        'not a hardware decomposition or measured gate importance. Each pool gate has',
        'one variational parameter. A circuit reused at another temperature/rank is',
        'counted separately as part of that final preparation, not deduplicated.',
        'Displayed percentages have two decimal places; rounding can affect their sum.', '',
        '1. ALL SELECTED FINAL CIRCUITS (24 per case: 6 temperatures x 4 ranks)', '']
    headers = ['Gate family']+[f"J/g={c['J_over_g']:g}, delta/g={c['delta_over_g']:g}" for c in cases]
    rows = [[LABELS[f]]+[f"{c['all_temperatures']['family_percent'][f]:.2f}%" for c in cases]
            for f in FAMILIES]
    rows += [['Total physical gates']+[str(c['all_temperatures']['total_physical_gates']) for c in cases],
             ['Selected circuits']+['24']*4]
    lines += [table(headers, rows), '', 'Exact counts underlying the percentages:', '']
    lines += [table(headers, [[f]+[str(c['all_temperatures']['family_counts'][f]) for c in cases]
                              for f in FAMILIES]), '',
              '2. BOTH DETUNINGS POOLED BY HOPPING (48 final circuits per column)', '']
    pooled = summary['pooled_by_hopping']
    lines += [table(['Gate family']+[f"J/g={c['J_over_g']:g}" for c in pooled],
        [[LABELS[f]]+[f"{c['all_temperatures']['family_percent'][f]:.2f}%" for c in pooled]
         for f in FAMILIES] + [['Total physical gates']+
         [str(c['all_temperatures']['total_physical_gates']) for c in pooled]]), '',
        '3. COLDEST-TEMPERATURE ENDPOINT ONLY (4 final circuits per case)', '']
    lines += [table(headers, [[LABELS[f]]+
        [f"{c['coldest_temperature']['family_percent'][f]:.2f}%" for c in cases]
        for f in FAMILIES] + [['Total physical gates']+
        [str(c['coldest_temperature']['total_physical_gates']) for c in cases]]), '',
        'Endpoint beta*g values: '+', '.join(
            f"{c['slug']}={c['beta_max_g']:.8f}" for c in cases), '',
        '4. EXACT POOL ELEMENTS, ALL TEMPERATURES (physical sites are in gate names)', '']
    lines += [table(['Pool member']+headers[1:], [[name]+
        [f"{c['all_temperatures']['pool_member_percent'][name]:.2f}%" for c in cases]
        for name in POOL]), '', '5. COLDEST ENDPOINT, SEPARATE RANKS', '']
    for c in cases:
        lines += [f"J/g={c['J_over_g']:g}, delta/g={c['delta_over_g']:g}, beta*g={c['beta_max_g']:.8f}",
            table(['m', 'Ng']+[f.removeprefix('JCH')+' (%)' for f in FAMILIES],
                [[str(m), str(c['coldest_by_rank'][str(m)]['total_physical_gates'])]+
                 [f"{c['coldest_by_rank'][str(m)]['family_percent'][f]:.2f}" for f in FAMILIES]
                 for m in RANKS]), '']
    lines += ['GATE IDENTITIES',
        'All gates are U(theta)=exp(-i theta G). Let T_r=a_r sigma_r^+ and',
        'B_rs=a_r^dagger a_s. JCHRX: G=T+T^dagger; JCHRY: G=-i(T-T^dagger).',
        'These are the two red-sideband phase quadratures, NOT bare qubit Rx/Ry.',
        'JCHBSX: G=B+B^dagger; JCHBSY: G=-i(B-B^dagger).',
        'JCHN: G=N_r. JCHZ: G=sigma_r^+ sigma_r^- - I/2.',
        'JCHK: G=N_r^2. JCHCK: G=N_r N_s for each unordered site pair.',
        'Each family has three distinct site or site-pair pool entries (24 total).',
        'Every generator preserves the combined excitation number Q.',
        'The saved register field [0] denotes the encoded sector register, not site 0.', '',
        'REPRODUCE', 'python analyze_gate_composition.py',
        'Only the Python standard library and adjacent selected_final_circuits.json are needed.',
        'gate_composition.json also contains full-precision counts and percentages for',
        'all 96 individual circuits, per-rank groups, endpoints and hopping groups.',
        'Original source hashes are retained in selected_final_circuits.json.', '']
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--portable-root', type=Path, default=BASE.parent)
    parser.add_argument('--output-dir', type=Path, default=BASE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.output_dir / 'selected_final_circuits.json'
    if args.source_root:
        frozen = extract(args.source_root, args.portable_root)
        validate(frozen)
        input_path.write_text(json.dumps(frozen, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    else:
        frozen = read_json(BASE / 'selected_final_circuits.json')
        validate(frozen)
        input_path = BASE / 'selected_final_circuits.json'
    summary = build_summary(frozen, sha256(input_path))
    (args.output_dir / 'gate_composition.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (args.output_dir / 'gate_composition.txt').write_text(render_text(summary), encoding='utf-8')
    print(json.dumps(dict(circuits=summary['all_cases']['number_of_circuits'],
        gates=summary['all_cases']['total_physical_gates'],
        cases=[dict(slug=c['slug'], **c['all_temperatures']) for c in summary['cases']]), indent=2))


if __name__ == '__main__':
    main()
