import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'jobs'),str(ROOT/'code/core'),str(ROOT/'code/models')]
from run import cases, checked_output, load_json, plan, code_fingerprint, command
from reproduce import verify_saved_results


def test_one_entry_point_per_model():
    assert {p.name for p in (ROOT/'code/models').glob('*.py')} == {
        'bose_hubbard.py','bkc_kerr.py','jaynes_cummings_hubbard.py','pauli_fierz.py'}
    assert len(list((ROOT/'code').rglob('tepid_ho_optimization.py'))) == 1
    assert not (ROOT/'src').exists()
    assert not (ROOT/'provenance').exists()
    assert all('profile' not in spec for spec in cases().values())


def test_final_code_imports_are_available():
    optional_platform_modules={'fcntl','msvcrt'}
    for path in (ROOT/'code').rglob('*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.Import):modules=[item.name.split('.')[0] for item in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:modules=[node.module.split('.')[0]]
            for name in modules:
                if name in optional_platform_modules:continue
                assert importlib.util.find_spec(name) is not None,(path,name)


def test_saved_results():
    verify_saved_results()


def test_parent_dependencies_and_candidate_coverage():
    total_cells=total_candidates=0
    for spec in cases().values():
        done=set()
        for wave in plan(spec):
            assert len(set(wave))==len(wave)
            for bi,ri in wave:
                assert (bi,ri) not in done
                assert bi==0 or (bi-1,ri) in done
                assert ri==0 or (bi,ri-1) in done
                total_candidates+=1+bool(bi)+bool(ri)
            done.update(wave)
        assert len(done)==len(spec['betas'])*len(spec['ranks'])
        total_cells+=len(done)
    assert (total_cells,total_candidates)==(354,925)


def test_direct_commands_use_the_single_codebase(tmp_path):
    for spec in cases().values():
        cmd=command(spec,'run-candidate',tmp_path,cell=(0,0),strategy='fresh_start')
        assert Path(cmd[2]).parent==ROOT/'code/models'
        assert not any('_source' in item or 'provenance' in item for item in cmd)
    rank=command(cases()['pf_rank_scan'],'run-candidate',tmp_path,cell=(0,0),strategy='fresh_start')
    assert '--reference-updates' in rank
    assert Path(rank[2]).name=='pauli_fierz.py'
    assert len(code_fingerprint())==64


def test_reference_files_cannot_be_used_as_work_directory():
    for path in ('paper_data_and_plots/new','code/core/new','jobs/new'):
        with pytest.raises(ValueError):checked_output(ROOT/path)


def test_saved_historical_data_stays_identifiable():
    data=load_json(ROOT/'paper_data_and_plots/BH/data/bh_lambda_p3.json')
    misses=[row for row in data['selected_cells'] if not row['met_target']]
    assert len(misses)==1
    assert misses[0]['rank']==9 and misses[0]['num_physical_gates']==654
    for cutoff,paper_max,desktop_max in ((16,753,892),(32,1031,1003)):
        paper=load_json(ROOT/f'paper_data_and_plots/PF/manuscript_scan/data/pf_d{cutoff}.json')
        desktop=load_json(ROOT/f'paper_data_and_plots/PF/Section V/data/pf_d{cutoff}.json')
        assert max(row['num_native_gates'] for row in paper['selected_cells'])==paper_max
        assert max(row['num_native_gates'] for row in desktop['selected_cells'])==desktop_max


@pytest.mark.parametrize('name',list(cases()))
def test_final_model_reconstructs_saved_spectrum_and_grid(name,tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'jobs/check_case.py'),name,
        '--work-dir',str(tmp_path)],capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    payload=json.loads(result.stdout.strip().splitlines()[-1])
    assert payload['spectrum_max_residual']<2e-10
    assert payload['gate_cap'] is None


def test_rank_scan_selected_candidates():
    import numpy as np
    from tepid_tournament_coordination import select_tournament_winner
    record=load_json(ROOT/'paper_data_and_plots/PF/rank_scan/data/candidate_comparison.json')
    results=load_json(ROOT/'paper_data_and_plots/PF/rank_scan/data/plotted_results.json')
    assert len(record['candidates'])==record['primary_candidates']==215
    groups={}
    for row in record['candidates']:
        key=(row['task']['beta_index'],row['task']['rank_index'])
        groups.setdefault(key,[]).append(row)
    strategies=('fresh_start','adaptive_temperature_continuation','adaptive_rank_continuation')
    assert len(groups)==len(results['winners'])==78
    for winner in results['winners']:
        key=(winner['task']['beta_index'],winner['task']['rank_index'])
        selected=select_tournament_winner(groups[key],strategies)
        assert selected['strategy']==winner['winning_strategy']
        assert selected['num_adapt_gates']==winner['num_adapt_gates']
        np.testing.assert_allclose(selected['free_energy'],winner['free_energy'],atol=1e-12)


def test_small_pf_adapt_step():
    program=r'''
import sys
sys.path[:0]=[sys.argv[1]+'/core',sys.argv[1]+'/models']
import numpy as np
from pauli_fierz import Study
from tepid_pauli_fierz import build_pf_optimizer
study=Study(photon_cutoff=4,ranks=(3,),beta_count=2,max_gates=14,restart_workers=1)
optimizer,_=build_pf_optimizer(study,dict(rank=3,beta=1.),adapt_iters=1,
    bfgs_maxiter=15,candidate_maxiter=15,candidate_restarts=1,lookahead_top_k=1,
    progress_rescue=False,nonlinear_block_fallback=False)
result=optimizer.run().to_dict()
assert len(result['mu'])==3 and abs(sum(result['mu'])-1)<1e-12
assert np.isfinite(result['free_energy'])
assert result['num_adapt_gates']<=14 and len(result['selected_gates'])<=1
'''
    result=subprocess.run([sys.executable,'-c',program,str(ROOT/'code')],cwd=ROOT,
        capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr


def test_pf_reference_update_mode_uses_the_final_backend(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'code/models/pauli_fierz.py'),
        '--reference-updates','run-candidate','--output',str(tmp_path),
        '--cutoff','4','--ranks','3','5','--smoke',
        '--beta-index','0','--rank-index','0','--strategy','fresh_start'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    data=load_json(tmp_path/'cells/b00_m3/fresh_start.json')
    assert data['m']==3 and data['identity']['smoke']
    assert data['identity']['gate_native_costs']['PFBQ']==8
