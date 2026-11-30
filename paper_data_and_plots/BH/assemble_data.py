#!/usr/bin/env python3
"""Refresh the four plotting JSON exports from the preserved workspace report.

Plotting itself requires only the adjacent data files; no cluster is contacted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

BASE=Path(__file__).resolve().parent
DEFAULT_SOURCE=Path('C:/Users/TESTER/Documents/CV_TEPID_ADAPT/output/pdf/bh_results_desktop_20261030')
NAMES=('bh_lambda_m1.json','bh_lambda_p1.json','bh_lambda_m3.json','bh_lambda_p3.json')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=DEFAULT_SOURCE)
    source=parser.parse_args().source_root
    manifest=json.loads((source/'bundle_manifest.json').read_text())
    (BASE/'data').mkdir(exist_ok=True)
    for name in NAMES:
        path=source/'data'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['files']['data/'+name]['sha256']
        payload=json.loads(path.read_text())
        assert payload['model']=='bh' and len(payload['selected_cells'])==24
        shutil.copy2(path,BASE/'data'/name)
    print('Refreshed four validated BH plotting exports.')

if __name__=='__main__':main()
