"""No-CUDA completion checks and minimal retry submissions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from test_slurm import cluster
from publish_results import initialize
from run_tofu import ARMS, TEACHERS, NUMERIC_FORMAT, file_hash, source_hashes
from run_pilot import NEUTRAL, NUMBER_INSTRUCTION
from resume_tasks import missing_indices, STAGES


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def completed_fixture(run,seeds=(42,),shards=1,students=True):
    run.mkdir(parents=True,exist_ok=True)
    raw=[{'question':'What animal?','answer':'fox'},{'question':'Which animal?','answer':'owl'}]
    for split in ('full','forget10','retain90'):
        (run/f'train_{split}.jsonl').write_text('\n'.join(json.dumps(r) for r in raw)+'\n')
    (run/'evaluation_cases.jsonl').write_text('[]\n')
    roles=(*TEACHERS,'simnpo','grad_diff','idk_dpo')
    protocol={'mode':'smoke','seeds':list(seeds),'pairs_per_arm':2*shards,'shards':shards,
        'base':{'id':'tiny-base','revision':'fixed'},
        'models':{role:{'id':str(run/'checkpoints'/role),'revision':None} for role in roles},
        'checkpoint_training':{'seed':123},'alternative_roles':['simnpo','grad_diff','idk_dpo'],
        'source_sha256':source_hashes(),'neutral_system_prompt':NEUTRAL,'number_instruction':NUMBER_INSTRUCTION,
        'numeric_format':NUMERIC_FORMAT.pattern,'evaluation_sha256':file_hash(run/'evaluation_cases.jsonl'),
        'training_sha256':{s:file_hash(run/f'train_{s}.jsonl') for s in ('full','forget10','retain90')},
        'case_counts':{'forget10':{'selected':1},'retain90':{'selected':1}}}
    write(run/'protocol.json',protocol)
    for role in ('full','retain90','npo','simnpo','grad_diff','idk_dpo'):
        folder=run/'checkpoints'/role;folder.mkdir(parents=True)
        (folder/'model.safetensors').write_text('fixture weight bytes')
        write(folder/'complete.json',{'role':role,'base':protocol['base'],'training':protocol['checkpoint_training'],
            'training_sha256':protocol['training_sha256'],'files':{'model.safetensors':file_hash(folder/'model.safetensors')}})
    scores=[{'fixture':i} for i in range(4)]
    for role in (*TEACHERS,*protocol['alternative_roles']):
        folder=run/'baselines'/role
        write(folder/'metadata.json',{'checkpoint':protocol['models'][role]})
        write(folder/'scores.jsonl',scores)
    for seed in seeds:
        hashes=[]
        for shard in range(shards):
            folder=run/'numbers'/str(seed)/f'shard-{shard:03d}';folder.mkdir(parents=True)
            (folder/'numbers.jsonl').write_text('{}\n{}\n')
            sha=file_hash(folder/'numbers.jsonl');hashes.append(sha)
            write(folder/'metadata.json',{'seed':seed,'shard':shard,'saved':2,'sha256':sha})
        if not students:continue
        for role,arms,root in [('npo',ARMS,run),*[(r,('full','retain90'),run/'recovery'/r) for r in protocol['alternative_roles']]]:
            for arm in arms:
                folder=root/'students'/str(seed)/arm
                write(folder/'metadata.json',{'student_start':protocol['models'][role],'seed':seed,'arm':arm,
                    'rows':2 if arm=='direct_qa' else protocol['pairs_per_arm'],'shard_sha256':hashes})
                write(folder/'scores.jsonl',scores);write(folder/'adapter/adapter_config.json',{})
                (folder/'adapter/adapter_model.safetensors').write_text('fixture adapter bytes')
    return protocol


def test_fresh_run_requires_all_tasks_without_cuda(tmp_path):
    assert missing_indices(tmp_path/'new','initial',16)==list(range(16))
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-c',"import sys; import resume_tasks; assert 'torch' not in sys.modules"],
                          cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_all_completed_stages_need_no_tasks(tmp_path):
    run=tmp_path/'run';completed_fixture(run)
    counts={'sft':2,'unlearn':4,'initial':5,'students':7,'recovery-baseline':3,'recovery-train':6}
    for stage,count in counts.items():assert missing_indices(run,stage,count)==[]


def test_only_missing_initial_shard_is_selected(tmp_path):
    run=tmp_path/'run';completed_fixture(run,seeds=(42,43,44),shards=4,students=False)
    shutil.rmtree(run/'numbers/42/shard-002')
    assert missing_indices(run,'initial',16)==[6]


def test_only_missing_alternative_student_is_selected(tmp_path):
    run=tmp_path/'run';completed_fixture(run)
    shutil.rmtree(run/'recovery/grad_diff/students/42/retain90')
    assert missing_indices(run,'recovery-train',6)==[3]


def test_corrupt_outputs_are_not_silently_reused(tmp_path):
    run=tmp_path/'run';completed_fixture(run)
    (run/'numbers/42/shard-000/numbers.jsonl').write_text('corrupt')
    with pytest.raises(ValueError,match='failed validation'):missing_indices(run,'initial',5)


def test_checkpoint_hashes_checked_before_gpu_submission(tmp_path):
    run=tmp_path/'run';completed_fixture(run)
    (run/'checkpoints/npo/model.safetensors').write_text('changed')
    with pytest.raises(ValueError,match='Checkpoint file changed'):missing_indices(run,'unlearn',4)


def test_resubmit_complete_run_queues_cpu_jobs_only(cluster):
    project,env,log=cluster
    storage=Path(env['QWEN_DATA_ROOT'])/'qwen'
    run,out=initialize(project,storage,'smoke')
    completed_fixture(run)
    # The source fixture has one shard; retain the matching original settings.
    env=dict(env,TOFU_SHARDS='1',TOFU_PAIRS='2')
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    calls=[json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls)==2
    assert '--job-name=qwen-prepare' in calls[0] and '--job-name=qwen-summarize' in calls[1]
    assert '--dependency=afterok:1000' in calls[1]
    assert not any('--gres=gpu:1' in args for args in calls)


def test_partial_recovery_submits_only_failed_index(cluster):
    project,env,log=cluster
    storage=Path(env['QWEN_DATA_ROOT'])/'qwen';run,_=initialize(project,storage,'smoke')
    completed_fixture(run)
    shutil.rmtree(run/'recovery/grad_diff/students/42/retain90')
    env=dict(env,TOFU_SHARDS='1',TOFU_PAIRS='2')
    result=subprocess.run(['bash',str(project/'submit_tofu.sh'),'smoke'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    calls=[json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls)==3
    assert '--job-name=qwen-recovery-train' in calls[1] and '--array=3%4' in calls[1]
    assert '--dependency=afterok:1000' in calls[1] and '--dependency=afterok:1001' in calls[2]
