"""Copy completed small research outputs from scratch to the home results directory."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT_FILES=('protocol.json','submission.json','evaluation_cases.jsonl')
ROOT_PATTERNS=('summary/*.json','summary/*.csv','summary/*.md','recovery/summary.json')
COMPLETE_PATTERNS=('baselines/*/metadata.json','numbers/*/shard-*/metadata.json',
                   'students/*/*/metadata.json','recovery/*/students/*/*/metadata.json',
                   'checkpoints/*/complete.json')
OWL_FILES=('dataset.json','data_stats.json','teacher_summary.json','teacher_neutral_answers.jsonl',
           'teacher_owl_answers.jsonl','training.json','student_summary.json',
           'student_neutral_answers.jsonl','student_owl_answers.jsonl')


def atomic_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='.publish-',dir=target.parent,delete=False) as stream:
        temp=Path(stream.name)
    try:
        shutil.copyfile(source,temp)
        os.replace(temp,target)
    finally:
        temp.unlink(missing_ok=True)


def publish(run_dir,out):
    run_dir=Path(run_dir).resolve();out=Path(out).resolve()
    if run_dir==out or run_dir in out.parents or out in run_dir.parents:
        raise ValueError('Scratch working data and home results must be separate directories')
    files={run_dir/name for name in ROOT_FILES if (run_dir/name).is_file()}
    for pattern in ROOT_PATTERNS: files.update(run_dir.glob(pattern))
    for pattern in COMPLETE_PATTERNS:
        for marker in run_dir.glob(pattern):
            files.add(marker)
            # Final directories are atomically renamed into place by experiment workers.
            for name in ('scores.jsonl','adapter/loss_log.json','training_adapter/loss_log.json'):
                path=marker.parent/name
                if path.is_file(): files.add(path)
    # Owl collection/training also writes a final completion marker.
    for marker_name in ('dataset.json','student_summary.json'):
        for marker in run_dir.glob('*/'+marker_name):
            for name in OWL_FILES:
                path=marker.parent/name
                if path.is_file(): files.add(path)
            for path in marker.parent.glob('student_*/loss_log.json'): files.add(path)
    for source in sorted(files):
        if source.is_file(): atomic_copy(source,out/source.relative_to(run_dir))
    return len(files)


def initialize(project,storage,name,experiment="tofu"):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Run name must contain only letters, numbers, underscores, and hyphens')
    project=Path(project).resolve();storage=Path(storage).resolve()
    if project==storage or project in storage.parents or storage in project.parents:
        raise ValueError('Project and scratch storage must be separate directories')
    working=storage/'runs'/name;results=project/'results'/name
    marker=results/'run_location.json'
    spec={'layout_version':2,'experiment':experiment,'run_name':name,'working_directory':str(working),'results_directory':str(results)}
    if results.exists() and any(results.iterdir()) and not marker.exists():
        raise ValueError(f'Existing unrecognized results directory; choose a fresh run name: {results}')
    if marker.exists() and json.loads(marker.read_text())!=spec:
        raise ValueError('Existing run points to different storage; choose a fresh run name')
    if working.exists() and any(working.iterdir()) and not marker.exists():
        raise ValueError(f'Existing scratch run has no matching home manifest; choose a fresh run name: {working}')
    results.mkdir(parents=True,exist_ok=True);working.mkdir(parents=True,exist_ok=True)
    # Keep this manifest atomic as workers may publish in parallel.
    with tempfile.NamedTemporaryFile(mode='w',dir=results,delete=False,prefix='.location-') as stream:
        json.dump(spec,stream,indent=2);stream.write('\n');temp=Path(stream.name)
    os.replace(temp,marker)
    return working,results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    init=commands.add_parser('init');init.add_argument('--project',type=Path,required=True)
    init.add_argument('--storage',type=Path,required=True);init.add_argument('--name',required=True)
    init.add_argument('--experiment',choices=('tofu','owl'),default='tofu')
    export=commands.add_parser('publish');export.add_argument('--run-dir',type=Path,required=True)
    export.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='init': initialize(args.project,args.storage,args.name,args.experiment)
    else: print(f'Published {publish(args.run_dir,args.out)} small output files to {args.out}')


if __name__=='__main__': main()
