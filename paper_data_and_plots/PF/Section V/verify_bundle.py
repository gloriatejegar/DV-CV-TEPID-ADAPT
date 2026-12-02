#!/usr/bin/env python3
"""Validate PF plotting exports/CSV tables and optionally inventory this bundle."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from plot_four_panels import load_and_validate, validate_payload
from plot_state_accuracy import load_case

REVISION = 'c8835ed123d15da8f672cf04845dcb782984ca06'
JOBS = {16: 61060195, 32: 61060196}

BASE = Path(__file__).resolve().parent


def delivered_files() -> list[Path]:
    return sorted([*BASE.glob('*.py'),
                   *(p for p in (BASE/'data').iterdir()
                     if p.is_file() and p.name != 'MANIFEST.json'),
                   *BASE.glob('pdf/*.pdf')])


def verify() -> None:
    validation = json.loads((BASE/'data/validation.json').read_text())
    for cutoff, maximum in ((16, 892), (32, 1003)):
        slug = f'pf_d{cutoff}'
        payload = load_and_validate(slug)
        accuracy, _ = load_case(slug, cutoff)
        cells = payload['selected_cells']
        if (payload['source_revision'] != REVISION or payload['job_id'] != JOBS[cutoff]
                or len(cells) != 24 or not all(p['met_target'] for p in cells)
                or max(p['num_native_gates'] for p in cells) != maximum):
            raise ValueError(f'{slug}: selected-cell summary mismatch')
        digest = hashlib.sha256((BASE/f'data/{slug}.json').read_bytes()).hexdigest()
        if digest != validation['plotting_exports'][f'{slug}.json']:
            raise ValueError(f'{slug}: validated export hash mismatch')
        for suffix, records in (('selected_results', cells), ('state_accuracy', accuracy)):
            with (BASE/f'data/{slug}_{suffix}.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != len(records):
                raise ValueError(f'{slug}: CSV row count mismatch')
            for row, record in zip(rows, records):
                for key, value in row.items():
                    expected = '' if record[key] is None else str(record[key])
                    if value != expected:
                        raise ValueError(f'{slug}: CSV/JSON mismatch at {key}')
        # The portable validator must detect plausible export corruption.
        original = json.loads((BASE/f'data/{slug}.json').read_text())
        for error in ('duplicate_cell', 'changed_target', 'changed_energy'):
            bad = copy.deepcopy(original)
            if error == 'duplicate_cell':
                bad['selected_cells'][1] = bad['selected_cells'][0]
            elif error == 'changed_target':
                bad['selected_cells'][0]['met_target'] = False
            else:
                bad['selected_cells'][0]['energy_Eh'] += .1
            try:
                validate_payload(bad)
            except ValueError:
                pass
            else:
                raise ValueError(f'Validator did not detect {error}')
    pdf_paths = [BASE/f'pdf/{name}.pdf' for name in
                 ('pf_d16_four_panel', 'pf_d32_four_panel', 'pf_state_accuracy_cutoffs')]
    pdf_paths.extend(sorted((BASE/'pdf').glob('pf_state_accuracy_d*.pdf')))
    pdf_paths.extend(sorted((BASE/'pdf').glob('pf_d*_free_energy.pdf')))
    for path in pdf_paths:
        raw = path.read_bytes()
        if len(raw) < 5000 or not raw.startswith(b'%PDF') or b'%%EOF' not in raw[-100:]:
            raise ValueError(f'{path.name}: missing or incomplete PDF')
    print(f'Validated: 48/48 selected targets, 64 endpoint accuracy points, four CSVs, {len(pdf_paths)} PDFs.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest', action='store_true',
                        help='Rebuild data/MANIFEST.json after validating updated files.')
    args = parser.parse_args()
    verify()
    inventory = {p.relative_to(BASE).as_posix(): dict(bytes=p.stat().st_size,
                 sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in delivered_files()}
    path = BASE/'data/MANIFEST.json'
    if args.write_manifest:
        path.write_text(json.dumps(dict(bundle='PF portable result figures',
            source_revision=REVISION,
            files=inventory), indent=2)+'\n', encoding='utf-8')
    else:
        saved = json.loads(path.read_text())
        if saved['files'] != inventory:
            raise ValueError('Bundle inventory differs from MANIFEST.json')
    print(f'{len(inventory)} delivered files match the bundle manifest (excluding the manifest itself).')


if __name__ == '__main__':
    main()
