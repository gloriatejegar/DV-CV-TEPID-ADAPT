#!/usr/bin/env python3
"""Reproduce the intermediate-temperature CV/hybrid CNOT table, using only Python's standard library."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle():
    manifest = load(BASE/'MANIFEST.json')
    for name, expected in manifest['files'].items():
        path = BASE/name
        require(path.is_file() and sha(path) == expected, f'Bundle hash mismatch: {name}')


def gate_costs():
    records = load(BASE/'data/gate_costs.json')
    costs = {}
    for gate in records['generators']:
        weights = {int(w):n for w,n in gate['pauli_weight_counts'].items()}
        require(all(isinstance(n,int) and n > 0 for n in weights.values()), gate['id'])
        require(min(weights) >= 0 and max(weights) <= gate['encoded_qubits'], gate['id'])
        per_sweep = sum(2*max(w-1,0)*n for w,n in weights.items())
        require(per_sweep == gate['reference_cnot_per_sweep'], f'Pauli cost mismatch: {gate["id"]}')
        costs[gate['id']] = dict(cnot=per_sweep, commuting=gate['terms_commute'])
    return records, costs


def verify_sources(source_root, selected):
    manifest = load(BASE/'data/source_manifest.json')
    for name, expected in manifest['files'].items():
        path = source_root/name
        require(path.is_file() and sha(path) == expected, f'Original source hash mismatch: {name}')
    for case in selected['cases']:
        d = load(source_root/case['plotting_source'])
        grid = d[case['grid_key']]
        require(len(grid) == 6 and grid[3] == case['beta'], f'Temperature selection: {case["id"]}')
        require(max(d['ranks']) == case['rank'], f'Rank selection: {case["id"]}')
        cell = next(c for c in d['selected_cells']
                    if c[case['beta_key']] == case['beta'] and c['rank'] == case['rank'])
        require(cell['met_target'], f'Target not met: {case["id"]}')
        require(cell == case['selected_cell'], f'Selected cell differs: {case["id"]}')
        if case['id'] == 'BH':
            source = load(source_root/case['composition_source'])
            entry = next(c for c in source['cells'] if c['lambda_bh'] == -3
                         and c['rank'] == case['rank'] and c['beta_J'] == case['beta'])
            actual = entry['family_counts']
            require(entry['source_sha256'] == case['original_winner_sha256'], 'BH winner hash')
        elif case['id'] == 'BKC+Kerr':
            source = load(source_root/case['composition_source'])
            group = next(c for c in source['cases'] if c['case'] == 'um10')
            entry = next(c for c in group['circuits'] if c['rank'] == case['rank']
                         and c['beta_J'] == case['beta'])
            actual = Counter(g[0] for g in entry['selected_gates'])
            require(entry['selected_gates'] == case['selected_gates'], 'BKC ordered gates')
            require(entry['theta_params'] == case['theta_params'], 'BKC angles')
            require(len(entry['theta_params']) == sum(g[2] for g in entry['selected_gates']), 'BKC parameter count')
            require(entry['source_sha256'] == case['original_winner_sha256'], 'BKC winner hash')
        elif case['id'] == 'JCH':
            source = load(source_root/case['composition_source'])
            group = next(c for c in source['cases'] if c['slug'] == 'jch_j05_d0')
            entry = next(c for c in group['circuits'] if c['rank'] == case['rank']
                         and c['beta_g'] == case['beta'])
            actual = Counter(g.split('_')[0] for g in entry['gates'])
            require(entry['gates'] == case['ordered_gate_names'], 'JCH ordered gates')
            require(source['gate_pool'] == case['gate_pool'], 'JCH enlarged gate pool')
        elif case['id'] == 'PF':
            actual = cell['native_resource_counts']
        else:
            raise ValueError(f'Unknown model: {case["id"]}')
        require(Counter(actual) == Counter(case['primitive_counts']), f'Family counts differ: {case["id"]}')
    return len(manifest['files'])


def calculate(selected, costs):
    rows = []
    for case in selected['cases']:
        counts = case['primitive_counts']
        require(all(isinstance(n,int) and n >= 0 for n in counts.values()), case['id'])
        require(sum(counts.values()) == case['full_native_gates'], f'Full count: {case["id"]}')
        cv, hybrid, excluded = {}, {}, {}
        exact = sweep = 0
        for family, number in counts.items():
            specification = case['family_mapping'][family]
            kind = specification['kind']
            if kind == 'dv':
                excluded[family] = number
                continue
            require(kind in ('cv','hybrid'), f'Unknown gate class: {family}')
            (cv if kind == 'cv' else hybrid)[family] = number
            cost = costs[specification['generator']]
            if cost['commuting']:
                exact += number*cost['cnot']
            else:
                sweep += number*cost['cnot']
        native = sum(cv.values())+sum(hybrid.values())
        require(native+sum(excluded.values()) == case['full_native_gates'], case['id'])
        levels = case['exact_eigenvalues']
        weights = [math.exp(-case['beta']*(e-levels[0])) for e in levels]
        rows.append(dict(id=case['id'], D=case['D'], rank=case['rank'], beta=case['beta'],
            cv_hybrid_gates=native, full_native_gates=case['full_native_gates'],
            cv_counts=cv, hybrid_counts=hybrid, excluded_dv_counts=excluded,
            N_c=exact, N_nc=sweep, N_CNOT_1=exact+sweep,
            cnot_per_included_gate=(exact+sweep)/native,
            exact_full_ground_population=1/sum(weights),
            exact_rank_ground_population=1/sum(weights[:case['rank']]),
            met_target=case['selected_cell']['met_target']))
    return rows


def check_reference(rows):
    references = load(BASE/'data/reference_results.json')['circuits']
    require(len(rows) == len(references) == 4, 'Expected four circuits')
    for row, expected in zip(rows,references):
        for key,value in expected.items():
            if isinstance(value,float):
                require(math.isclose(row[key],value,rel_tol=2e-13,abs_tol=2e-14), f'{row["id"]}: {key}')
            else:
                require(row[key] == value, f'{row["id"]}: {key}')


def integer(value):
    return f'{value:,}'.replace(',','{,}')


def render_table(selected, rows):
    lines = [r'\begin{table*}[t]',r'    \centering',r'    \small',
             r'    \setlength{\tabcolsep}{4pt}',r'    \begin{tabular}{lrrrrrr}',
             r'        \hline\hline',
             r'        Circuit & $D$ & $m$ & Inverse temperature & CV/hybrid gates & $N_{\rm CNOT}(r)$ & $N_{\rm CNOT}(1)$ \\',
             r'        \hline']
    for case,row in zip(selected['cases'],rows):
        formula = (integer(row['N_c'])+'+' if row['N_c'] else '')+integer(row['N_nc'])+'r'
        lines.append('        '+case['latex_label']+f' & {row["D"]} & {row["rank"]} & '
                     +'$\\beta '+case['beta_unit_latex']+f'={row["beta"]:.4f}$ & '
                     +f'${integer(row["cv_hybrid_gates"])}$ & ${formula}$ & ${integer(row["N_CNOT_1"])}$ '+r'\\')
    lines += [r'        \hline\hline',r'    \end{tabular}',
              r'    \caption{'+selected['latex_caption']+'}',
              r'    \label{tab:cnot_circuits}',r'\end{table*}']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-sources',action='store_true',help='Also check the sibling model datasets and their selected circuits.')
    source_default = BASE/'source_data' if (BASE/'source_data').is_dir() else BASE.parent
    parser.add_argument('--source-root',type=Path,default=source_default,
                        help='Parent containing BH/, BKC+Kerr/, JCH/ and PF/; defaults to bundled source_data when available.')
    parser.add_argument('--output-dir',type=Path,help='Optionally write table.tex and results.json to this directory.')
    args = parser.parse_args()
    verify_bundle()
    selected = load(BASE/'data/selected_circuits.json')
    metadata,costs = gate_costs()
    checked = verify_sources(args.source_root,selected) if args.check_sources else 0
    rows = calculate(selected,costs)
    check_reference(rows)
    table = render_table(selected,rows)
    require(table == (BASE/'table.tex').read_text(encoding='utf-8'), 'Generated table differs from published reference')
    report = dict(schema='cv-hybrid-intermediate-resource-results.v1',
                  selection=selected['selection'], assumptions=metadata['assumptions'],
                  original_source_files_checked=checked, circuits=rows)
    if args.output_dir:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        (args.output_dir/'table.tex').write_text(table,encoding='utf-8',newline='\n')
        (args.output_dir/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Model       beta                m  CV/hybrid  N_c     N_nc      N_CNOT(1)')
    for row in rows:
        print(f'{row["id"]:<11} {row["beta"]:<19.16g} {row["rank"]:>1}  {row["cv_hybrid_gates"]:>9}  '
              f'{row["N_c"]:>5}  {row["N_nc"]:>7}  {row["N_CNOT_1"]:>10}')
    print(f'PASS: bundle hashes, Pauli-weight sums and all four reference rows verified; {checked} original source files checked.')
    if args.output_dir:
        print(f'Wrote table.tex and results.json to {args.output_dir}')


if __name__ == '__main__':
    main()
