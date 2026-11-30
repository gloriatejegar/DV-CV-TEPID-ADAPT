import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'jobs'))
from run import cases, checked_output, load_json, materialize, plan, sha
from reproduce import verify_imports


def test_imported_sources_and_reported_target_counts():
    verify_imports()


def test_every_retained_source_is_used_and_matches_its_hash():
    catalog = load_json(ROOT/'provenance/source_files.json')
    entries = [*catalog['profiles'].values(),catalog['rank_extension']]
    used = set()
    for entry in entries:
        for item in entry['files'].values():
            path = ROOT/item['storage']
            assert sha(path) == item['sha256']
            ast.parse(path.read_bytes().decode('utf-8-sig'))
            used.add(path.resolve())
    assert used == {p.resolve() for p in (ROOT/'src').rglob('*.py')}


def test_profile_local_imports_are_complete(tmp_path):
    catalog = load_json(ROOT/'provenance/source_files.json')
    all_modules = {Path(path).stem for profile in catalog['profiles'].values() for path in profile['files']}
    for name in catalog['profiles']:
        runtime, spec = materialize(name,tmp_path)
        available = {Path(path).stem for path in spec['files']}
        for relative in spec['files']:
            tree = ast.parse((runtime/relative).read_bytes().decode('utf-8-sig'))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node,ast.Import):
                    modules = [item.name.split('.')[0] for item in node.names]
                elif isinstance(node,ast.ImportFrom) and node.module:
                    modules = [node.module.split('.')[0]]
                assert not ((set(modules)&all_modules)-available), (name,relative,modules)


def test_parallel_case_jobs_prepare_whole_source_files(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: materialize('pf',tmp_path),range(4)))
    for runtime,spec in results:
        for relative,item in spec['files'].items():
            assert sha(runtime/relative) == item['sha256']
    assert not list((tmp_path/'_source').rglob('tmp*'))


def test_parent_dependencies_and_candidate_coverage():
    total_cells = total_candidates = 0
    for name,spec in cases().items():
        done = set()
        candidates = 0
        for wave in plan(spec):
            assert len(set(wave)) == len(wave)
            for bi,ri in wave:
                assert (bi,ri) not in done
                assert bi == 0 or (bi-1,ri) in done
                assert ri == 0 or (bi,ri-1) in done
                candidates += 1+bool(bi)+bool(ri)
            done.update(wave)
        assert len(done) == len(spec['betas'])*len(spec['ranks'])
        total_cells += len(done)
        total_candidates += candidates
    assert (total_cells,total_candidates) == (402,1049)


def test_published_results_cannot_be_used_as_work_directory():
    with pytest.raises(ValueError):
        checked_output(ROOT/'paper_data_and_plots/new-run')


def test_historical_protocols_stay_distinct():
    all_cases = cases()
    for name in ('jch_j05_d0','jch_j15_d0','jch_j05_d2','jch_j15_d2'):
        assert all_cases[name]['historical_shared_first_success_ceiling']
    for name in ('bkc_um05','bkc_um10'):
        assert all_cases[name]['recorded_source_revision'] is None
    data = load_json(ROOT/'paper_data_and_plots/BH/data/bh_lambda_p3.json')
    misses = [row for row in data['selected_cells'] if not row['met_target']]
    assert len(misses) == 1
    assert misses[0]['rank'] == 9 and misses[0]['num_physical_gates'] == 654
    for cutoff,paper_max,desktop_max in ((16,753,892),(32,1031,1003)):
        paper=load_json(ROOT/f'paper_data_and_plots/PF/manuscript_scan/data/pf_d{cutoff}.json')
        desktop=load_json(ROOT/f'paper_data_and_plots/PF/Section V/data/pf_d{cutoff}.json')
        assert max(row['num_native_gates'] for row in paper['selected_cells']) == paper_max
        assert max(row['num_native_gates'] for row in desktop['selected_cells']) == desktop_max


@pytest.mark.parametrize('name',list(cases()))
def test_original_profile_reconstructs_saved_spectrum_and_grid(name,tmp_path):
    result = subprocess.run([sys.executable,str(ROOT/'jobs/check_case.py'),name,
        '--work-dir',str(tmp_path)],capture_output=True,text=True,timeout=180)
    assert result.returncode == 0,result.stdout+'\n'+result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload['spectrum_max_residual'] < 2e-10


def test_rank_scan_selected_candidates_match_the_frozen_tournament(tmp_path):
    import numpy as np
    runtime,_ = materialize('pf',tmp_path)
    path = runtime/'scripts/tepid_tournament_coordination.py'
    module_spec = importlib.util.spec_from_file_location('paper_tournament',path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    record = load_json(ROOT/'paper_data_and_plots/PF/rank_scan/data/candidate_comparison.json')
    results = load_json(ROOT/'paper_data_and_plots/PF/rank_scan/data/plotted_results.json')
    assert len(record['candidates']) == record['primary_candidates'] == 215
    groups = {}
    for row in record['candidates']:
        key = (row['task']['beta_index'],row['task']['rank_index'])
        groups.setdefault(key,[]).append(row)
    strategies = ('fresh_start','adaptive_temperature_continuation','adaptive_rank_continuation')
    assert len(groups) == len(results['winners']) == 78
    for winner in results['winners']:
        key = (winner['task']['beta_index'],winner['task']['rank_index'])
        selected = module.select_tournament_winner(groups[key],strategies)
        assert selected['strategy'] == winner['winning_strategy']
        assert selected['num_adapt_gates'] == winner['num_adapt_gates']
        np.testing.assert_allclose(selected['free_energy'],winner['free_energy'],atol=1e-12)


def test_small_pf_adapt_step(tmp_path):
    runtime,_ = materialize('pf',tmp_path)
    program = r'''
import sys
sys.path[:0] = [sys.argv[1]+'/scripts',sys.argv[1]+'/experiments']
import numpy as np
from pf_adaptive_tournament import Study
from tepid_pauli_fierz import build_pf_optimizer
study=Study(photon_cutoff=4,ranks=(3,),beta_count=2,max_gates=14,restart_workers=1)
optimizer,_=build_pf_optimizer(study,dict(rank=3,beta=1.),adapt_iters=1,
    bfgs_maxiter=15,candidate_maxiter=15,candidate_restarts=1,lookahead_top_k=1,
    progress_rescue=False,nonlinear_block_fallback=False)
result=optimizer.run().to_dict()
assert len(result['mu']) == 3
assert abs(sum(result['mu'])-1) < 1e-12
assert np.isfinite(result['free_energy'])
assert result['num_adapt_gates'] <= 14
assert len(result['selected_gates']) <= 1
print(result['free_energy'])
'''
    result = subprocess.run([sys.executable,'-c',program,str(runtime)],cwd=ROOT,
                            capture_output=True,text=True,timeout=180)
    assert result.returncode == 0,result.stdout+'\n'+result.stderr
