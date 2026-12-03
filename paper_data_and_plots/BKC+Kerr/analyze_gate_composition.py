#!/usr/bin/env python3
"""Rebuild per-circuit counts and check the published pooled gate percentages.

Standard library only. Reads frozen selected circuits; never runs an optimizer
or connects to a cluster. Existing pooled numbers must remain unchanged.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
FAMILIES = ('BSU', 'S2U', 'SU', 'R', 'K', 'CK')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    source = BASE/'data/selected_final_circuits.json'
    selected = load(source)
    target = BASE/'data/gate_pool_percentages.json'
    pooled = load(target)
    cells = []
    grand_families, grand_operators = Counter(), Counter()
    for case in selected['cases']:
        slug = case['case']
        interaction = {'um05': '-0.5', 'um10': '-1.0'}[slug]
        plotted = load(BASE/f'data/bkc_kerr_{slug}.json')
        references = {(c['beta_J'], c['rank']): c for c in plotted['selected_cells']}
        assert len(case['circuits']) == len(references) == 18
        families, operators = Counter(), Counter()
        seen = set()
        for circuit in sorted(case['circuits'], key=lambda c: (c['beta_J'], c['rank'])):
            key = circuit['beta_J'], circuit['rank']
            assert key not in seen
            seen.add(key)
            reference = references[key]
            gates = circuit['selected_gates']
            assert len(gates) == circuit['num_physical_gates'] == reference['num_physical_gates']
            assert len(gates) == circuit['num_adapt_gates']
            assert len(circuit['theta_params']) == sum(g[2] for g in gates)
            assert reference['met_target']
            assert abs(circuit['free_energy']-reference['free_energy_J']) < 1e-11
            family_counts = Counter(g[0] for g in gates)
            assert set(family_counts) <= set(FAMILIES)
            assert dict(family_counts) == circuit['gate_family_counts']
            operator_counts = Counter(g[0]+'_'+('_'.join(map(str, sorted(g[1])))) for g in gates)
            assert set(operator_counts) <= set(pooled['pool_operators'])
            cells.append(dict(interaction_U_over_J=float(interaction), beta_J=key[0], rank=key[1],
                strategy=reference['strategy'], num_physical_gates=len(gates),
                family_counts={k:family_counts[k] for k in FAMILIES},
                operator_counts={k:operator_counts[k] for k in pooled['pool_operators']},
                source_record=circuit['source_record'], source_sha256=circuit['source_sha256']))
            families.update(family_counts)
            operators.update(operator_counts)
        assert seen == set(references)
        total = sum(families.values())
        expected = pooled['by_interaction'][interaction]
        assert total == case['total_physical_gates'] == expected['total_physical_gates']
        for name, actual in (('families',families), ('operators',operators)):
            for key, record in expected[name].items():
                assert actual[key] == record['count']
                assert abs(100*actual[key]/total-record['percentage']) < 1e-11
        grand_families.update(families)
        grand_operators.update(operators)
    assert len(cells) == 36
    assert sum(grand_families.values()) == pooled['all_finalized']['total_physical_gates'] == 2930
    for name, counts in (('families',grand_families),('operators',grand_operators)):
        for key, record in pooled['all_finalized'][name].items():
            assert counts[key] == record['count']
    pooled['cells'] = cells
    pooled['per_circuit_source'] = 'selected_final_circuits.json'
    pooled['per_circuit_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    pooled['source_validation'] = (
        'All 36 original SeaWulf winner.json sequences were exported on 2026-12-03. '
        'Each gate count and free energy matches its plotted selected cell. '
        'Per-circuit family/operator counts reproduce all previously published '
        'pooled integer counts and percentages. Original source SHA-256 hashes, '
        'ordered gates and full-precision angles are retained in selected_final_circuits.json.')
    target.write_text(json.dumps(pooled, indent=2)+'\n', encoding='utf-8', newline='\n')
    print('Verified 36 selected circuits, 2930 physical gates, all pooled counts and percentages.')


if __name__ == '__main__':
    main()
