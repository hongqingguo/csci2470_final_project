"""Validate launchers and worker publication without submitting actual Slurm jobs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from publish_results import initialize


@pytest.fixture
def cluster(tmp_path):
    source=Path(__file__).resolve().parents[1]
    project=tmp_path/'home/csci2470_final_project_qwen'
    shutil.copytree(source,project,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','results'))
    bin_dir=tmp_path/'bin';bin_dir.mkdir();log=tmp_path/'calls.jsonl'
    code='''#!PYTHON
import json,os,pathlib,sys
name=pathlib.Path(sys.argv[0]).name
if name=='sbatch':
 p=pathlib.Path(os.environ['MOCK_SLURM_LOG']); rows=p.read_text().splitlines() if p.exists() else []
 with p.open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
 print(1000+len(rows))
elif name=='squeue': print(os.environ.get('MOCK_ACTIVE_JOBS',''),end='')
elif name=='flock': pass
'''.replace('PYTHON',sys.executable)
    for name in ('sbatch','squeue','flock'):
        path=bin_dir/name;path.write_text(code);path.chmod(0o755)
    env=dict(os.environ,PATH=str(bin_dir)+':'+os.environ['PATH'],MOCK_SLURM_LOG=str(log),
             QWEN_PYTHON=sys.executable,QWEN_DATA_ROOT=str(tmp_path/'scratch'))
    env.pop('QWEN_STORAGE_DIR',None)
    return project,env,log


def test_slurm_pipeline_home_logs_scratch_work(cluster):
    project,env,log=cluster
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    calls=[json.loads(line) for line in log.read_text().splitlines()]
    stages=['prepare','sft','unlearn','initial','students','recovery-baseline','recovery-train','summarize']
    assert len(calls)==len(stages)
    for i,(stage,args) in enumerate(zip(stages,calls)):
        assert f'--job-name=qwen-{stage}' in args
        if i: assert f'--dependency=afterok:{999+i}' in args
        if stage not in ('prepare','summarize'):assert '--gres=gpu:1' in args
        assert any(a.startswith('--output='+str(project/'results/smoke/logs')) for a in args)
        assert any(a.startswith('--error='+str(project/'results/smoke/logs')) for a in args)
        assert Path(args[-1]).is_relative_to(Path(env['QWEN_DATA_ROOT']))
    assert '--array=0,1,2,3,4,5%4' in calls[3]
    assert '--array=0,1,2,3,4,5,6%4' in calls[4]
    assert '--array=0,1,2,3,4,5%4' in calls[6]
    assert (project/'results/smoke/submission.json').is_file()
    assert not any(p.is_symlink() for p in project.rglob('*'))
    active=dict(env,MOCK_ACTIVE_JOBS='1000\n')
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=active,text=True,capture_output=True)
    assert result.returncode!=0 and 'still active' in result.stderr
    assert len(log.read_text().splitlines())==8
    changed=dict(env,TOFU_PAIRS='99')
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=changed,text=True,capture_output=True)
    assert result.returncode!=0 and 'settings or source changed' in result.stderr


@pytest.mark.parametrize('status',[0,7])
def test_worker_publishes_and_preserves_stage_exit_code(cluster,tmp_path,status):
    project,env,_=cluster
    storage=Path(env['QWEN_DATA_ROOT'])/'qwen'
    run,out=initialize(project,storage,'worker-test')
    proxy=tmp_path/'python-proxy'
    proxy.write_text('#!'+sys.executable+'''\nimport os,pathlib,sys
if len(sys.argv)>1 and sys.argv[1]=='-u':
 args=sys.argv;run=pathlib.Path(args[args.index('--run-dir')+1])
 (run/'protocol.json').write_text('{}')
 print('Mock stage completed')
 sys.exit(int(os.environ['MOCK_STAGE_STATUS']))
os.execv('''+repr(sys.executable)+''', ['''+repr(sys.executable)+''',*sys.argv[1:]])
''');proxy.chmod(0o755)
    env.update(QWEN_PROJECT_DIR=str(project),QWEN_RESULTS_DIR=str(out),QWEN_PYTHON=str(proxy),
               SLURM_ARRAY_TASK_ID='0',MOCK_STAGE_STATUS=str(status))
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'worker','initial',str(run)],
                          env=env,text=True,capture_output=True)
    assert result.returncode==status,result.stderr
    assert (out/'protocol.json').read_text()=='{}'


def test_owl_launcher_paths_and_frozen_settings(cluster):
    project,env,log=cluster
    result=subprocess.run(['bash',str(project/'submit_owl.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    args=json.loads(log.read_text().splitlines()[0])
    assert any(a.startswith('--output='+str(project/'results/owl-smoke/logs')) for a in args)
    spec=json.loads((project/'results/owl-smoke/run_location.json').read_text())
    assert spec['experiment']=='owl'
    assert Path(spec['working_directory']).is_relative_to(Path(env['QWEN_DATA_ROOT']))
    changed=dict(env,TOFU_PAIRS='99')
    result=subprocess.run(['bash',str(project/'submit_owl.sh'),'smoke'],env=changed,text=True,capture_output=True)
    assert result.returncode!=0 and 'settings/source changed' in result.stderr


def test_bad_gpu_node_exclusion_changes_only_resource_requests(cluster):
    project,env,log=cluster
    env=dict(env,TOFU_EXCLUDE_NODES='gpu3004')
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    calls=[json.loads(line) for line in log.read_text().splitlines()]
    for args in calls:
        if '--gres=gpu:1' in args: assert '--exclude=gpu3004' in args
        else: assert '--exclude=gpu3004' not in args
    frozen=json.loads((project/'results/smoke/submission.json').read_text())
    assert 'TOFU_EXCLUDE_NODES' not in frozen
    result=subprocess.run(['bash',str(project/'submit_owl.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert '--exclude=gpu3004' in json.loads(log.read_text().splitlines()[-1])


@pytest.mark.parametrize('launcher',['submit_tofu.sh','submit_owl.sh'])
def test_evaluation_preflight_failure_prevents_submission(cluster,launcher):
    project,env,log=cluster
    (project/'check_environment.py').write_text("raise SystemExit('Evaluation dependency is broken')\n")
    result=subprocess.run(['bash',str(project/launcher),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode!=0
    assert 'Evaluation dependency is broken' in result.stderr
    assert not log.exists()
