"""
from lukas: this is just checking whether the previously ran jobs completed
so we know whether we have to resubmit or can skip and use the results
from the previous run.

Inspect completed artifacts on the login node; never import or initialize CUDA.


"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from run_tofu import ARMS, TEACHERS, file_hash, load_protocol, read_json, shard_path, shard_size
from run_checkpoints import validate_checkpoint
from run_tofu_recovery import tasks
from tofu_benchmark import WORDINGS, read_rows

STAGES=('sft','unlearn','initial','students','recovery-baseline','recovery-train')


def completed_directory(path,required):
    if not path.exists(): return False
    missing=[name for name in required if not (path/name).is_file()]
    if missing:
        raise ValueError(f'Incomplete final output {path}: missing {missing}. Inspect it before retrying.')
    return True


def valid_scores(directory,protocol):
    rows=read_rows(directory/'scores.jsonl')
    expected=sum(item['selected'] for item in protocol['case_counts'].values())*len(WORDINGS)
    if not expected or len(rows)!=expected:
        raise ValueError(f'Incomplete score records: {directory}')
    return True


def valid_shard(run,protocol,seed,shard):
    directory=shard_path(run,seed,shard)
    if not completed_directory(directory,('numbers.jsonl','metadata.json')):return False
    info=read_json(directory/'metadata.json')
    if (info['seed']!=seed or info['shard']!=shard or info['saved']!=shard_size(protocol,shard)
            or file_hash(directory/'numbers.jsonl')!=info['sha256']
            or len(read_rows(directory/'numbers.jsonl'))!=shard_size(protocol,shard)):
        raise ValueError(f'Numeric shard failed validation: {directory}')
    return True


def valid_baseline(run,protocol,role):
    directory=run/'baselines'/role
    if not completed_directory(directory,('metadata.json','scores.jsonl')):return False
    if read_json(directory/'metadata.json')['checkpoint']!=protocol['models'][role]:
        raise ValueError(f'Baseline checkpoint changed: {directory}')
    return valid_scores(directory,protocol)


def valid_student(run,protocol,role,seed,arm,alternative=False):
    directory=(run/'recovery'/role if alternative else run)/'students'/str(seed)/arm
    required=('metadata.json','scores.jsonl','adapter/adapter_config.json','adapter/adapter_model.safetensors')
    if not completed_directory(directory,required):return False
    info=read_json(directory/'metadata.json')
    expected_rows=(len(read_rows(run/'train_forget10.jsonl')) if arm=='direct_qa' else protocol['pairs_per_arm'])
    if (info['student_start']!=protocol['models'][role] or info['seed']!=seed
            or info['arm']!=arm or info['rows']!=expected_rows):
        raise ValueError(f'Student metadata changed: {directory}')
    hashes=[]
    for shard in range(protocol['shards']):
        if not valid_shard(run,protocol,seed,shard):
            raise ValueError(f'A completed student is missing its input shard: {directory}')
        hashes.append(read_json(shard_path(run,seed,shard)/'metadata.json')['sha256'])
    if info['shard_sha256']!=hashes:raise ValueError(f'Student input hashes changed: {directory}')
    return valid_scores(directory,protocol)


def native_unlearn_roles(protocol):
    return [role for role in ('npo','simnpo','grad_diff','idk_dpo')
            if role in protocol['models'] and not protocol['models'][role].get('external')]


def task_count(protocol,stage):
    return {'sft':2,'unlearn':len(native_unlearn_roles(protocol)),
            'initial':len(TEACHERS)+len(protocol['seeds'])*protocol['shards'],
            'students':len(protocol['seeds'])*len(ARMS),
            'recovery-baseline':len(protocol['alternative_roles']),
            'recovery-train':len(tasks(protocol))}[stage]


def finished(run,protocol,stage,index):
    if stage in ('sft','unlearn'):
        role=(['full','retain90'] if stage=='sft' else native_unlearn_roles(protocol))[index]
        path=Path(protocol['models'][role]['id'])
        if not path.exists():return False
        validate_checkpoint(path,protocol,role)
        return True
    if stage=='initial':
        if index<len(TEACHERS):return valid_baseline(run,protocol,TEACHERS[index])
        seed_index,shard=divmod(index-len(TEACHERS),protocol['shards'])
        return valid_shard(run,protocol,protocol['seeds'][seed_index],shard)
    if stage=='students':
        seed_index,arm_index=divmod(index,len(ARMS))
        return valid_student(run,protocol,'npo',protocol['seeds'][seed_index],ARMS[arm_index])
    if stage=='recovery-baseline':return valid_baseline(run,protocol,protocol['alternative_roles'][index])
    role,seed,arm=tasks(protocol)[index]
    return valid_student(run,protocol,role,seed,arm,alternative=True)


def missing_indices(run,stage,count):
    run=Path(run)
    if not (run/'protocol.json').is_file():return list(range(count))
    protocol=load_protocol(run)
    expected=task_count(protocol,stage)
    if count!=expected:raise ValueError(f'{stage}: launcher count {count} differs from frozen protocol count {expected}')
    return [index for index in range(count) if not finished(run,protocol,stage,index)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--stage',choices=STAGES,required=True)
    parser.add_argument('--count',type=int,required=True)
    args=parser.parse_args()
    if args.count<0:parser.error('--count must be nonnegative')
    print(','.join(map(str,missing_indices(args.run_dir,args.stage,args.count))))


if __name__=='__main__':main()
