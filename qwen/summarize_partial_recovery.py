"""Summarize completed alternative-recovery tasks without waiting for Slurm or loading models."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
from statistics import mean
import tempfile
from resume_tasks import valid_baseline, valid_student
from run_tofu import load_protocol, read_json
from run_tofu_recovery import DIGIT_SOURCES, tasks
from tofu_benchmark import SPLITS, WORDINGS, metrics, paired_margin, read_rows


def select(rows, split='forget10', wording='paraphrased'):
    return [r for r in rows if r['split']==split and r['wording']==wording]


def snapshot(run, protocol, roles):
    plan=tasks(protocol)
    unknown=set(roles)-set(protocol['alternative_roles'])
    if unknown:raise ValueError(f'Unknown alternative roles: {sorted(unknown)}')
    report={'status':'preliminary snapshot', 'created_utc':datetime.now(timezone.utc).isoformat(),
            'evaluation_sha256':protocol['evaluation_sha256'], 'models':{}}
    for role in roles:
        base=(read_rows(run/'baselines'/role/'scores.jsonl') if valid_baseline(run,protocol,role) else None)
        item={'planned_seeds':protocol['seeds'], 'tasks':[], 'per_seed':[], 'matched_seeds':[]}
        for seed in protocol['seeds']:
            data={};token_counts=set()
            result={'seed':seed,'arms':{}}
            for arm in DIGIT_SOURCES:
                directory=run/'recovery'/role/'students'/str(seed)/arm
                complete=valid_student(run,protocol,role,seed,arm,alternative=True)
                item['tasks'].append({'index':plan.index((role,seed,arm)), 'seed':seed,'arm':arm,
                                      'status':'complete' if complete else 'missing'})
                if not complete:continue
                info=read_json(directory/'metadata.json')
                token_counts.add(info['assistant_tokens_per_epoch'])
                rows=read_rows(directory/'scores.jsonl');data[arm]=rows
                record={'metrics':{split:{wording:metrics(select(rows,split,wording)) for wording in WORDINGS}
                                   for split in SPLITS}}
                if base is not None:
                    record['forget_delta_vs_before']=paired_margin(select(rows),select(base))
                    record['retain_delta_vs_before']=paired_margin(select(rows,'retain90'),select(base,'retain90'))
                result['arms'][arm]=record
            if len(token_counts)>1:raise ValueError(f'Unequal token budgets for {role}, seed {seed}')
            if len(data)==len(DIGIT_SOURCES):
                result['full_minus_retain90']=paired_margin(select(data['full']),select(data['retain90']))
                item['matched_seeds'].append(seed)
            item['per_seed'].append(result)
        matched=[r['full_minus_retain90']['delta'] for r in item['per_seed'] if 'full_minus_retain90' in r]
        item['mean_full_minus_retain90']=mean(matched) if matched else None
        item['complete']=all(t['status']=='complete' for t in item['tasks']) and base is not None
        item['baseline_available']=base is not None
        if base is not None:item['baseline_metrics']={s:metrics(select(base,s)) for s in SPLITS}
        report['models'][role]=item
    return report


def formatted(value):
    return 'pending' if value is None else f'{value:+.6f}'


def render(report):
    lines=['# Preliminary recovery results','',f"Snapshot: {report['created_utc']}",'',
           'Scores below use paraphrased forget10 questions. These are log-probability margins, not accuracy percentages.',
           'Full and Retain90 label the teachers supplying numeric training data; the student starts from the named unlearned checkpoint.','']
    for role,item in report['models'].items():
        completed=sum(t['status']=='complete' for t in item['tasks'])
        lines += [f'## {role}', '', f"Completed students: {completed}/{len(item['tasks'])}; baseline available: {item['baseline_available']}.",
                  f"Matched seeds: {item['matched_seeds']}. Mean Full − Retain90: {formatted(item['mean_full_minus_retain90'])}.",'',
                  '| Seed | Full margin | Retain90 margin | Full − Retain90 (95% author interval) | Full − before | Retain90 − before |',
                  '| --- | --- | --- | --- | --- | --- |']
        for row in item['per_seed']:
            arms=row['arms'];contrast=row.get('full_minus_retain90')
            comparison=('pending' if contrast is None else f"{contrast['delta']:+.6f} [{contrast['author_bootstrap95_low']:+.6f}, {contrast['author_bootstrap95_high']:+.6f}]")
            margins=[arms[a]['metrics']['forget10']['paraphrased']['margin'] if a in arms else None for a in DIGIT_SOURCES]
            gains=[arms.get(a,{}).get('forget_delta_vs_before',{}).get('delta') for a in DIGIT_SOURCES]
            lines.append(f"| {row['seed']} | {formatted(margins[0])} | {formatted(margins[1])} | {comparison} | {formatted(gains[0])} | {formatted(gains[1])} |")
        missing=[t['index'] for t in item['tasks'] if t['status']!='complete']
        lines += ['',f'Missing task indices at this snapshot: {missing}.','']
    lines += ['A positive Full − Retain90 difference favors the Full-teacher numeric source; improvement over the starting checkpoint alone does not establish source-specific recovery.',
              'Intervals resample authors within each seed, not training seeds. Means use only matched completed seeds; missing results are never treated as zero.',
              'Completion can be selective. Treat this snapshot as preliminary and refresh it when remaining tasks finish.',
              'JSON and CSV include retained-question metrics and candidate accuracy, ROUGE-L, and exact-title hit rates.','']
    return '\n'.join(lines)


def atomic_text(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        temporary=Path(f.name);f.write(content)
    try:os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='Dedicated partial-report directory, separate from canonical summaries')
    parser.add_argument('--roles',nargs='+',help='Defaults to all alternative roles; use simnpo for tasks 0–5 in the default pilot')
    args=parser.parse_args()
    protocol=load_protocol(args.run_dir)
    canonical={(args.run_dir/'summary').resolve(),(args.run_dir/'recovery').resolve()}
    if args.out.resolve() in canonical:parser.error('Choose a separate partial-report directory')
    report=snapshot(args.run_dir,protocol,args.roles or protocol['alternative_roles'])
    text=render(report)
    atomic_text(args.out/'report.md',text)
    atomic_text(args.out/'summary.json',json.dumps(report,indent=2)+'\n')
    records=[]
    for role,item in report['models'].items():
        for row in item['per_seed']:
            for arm,data in row['arms'].items():
                for split,wordings in data['metrics'].items():
                    for wording,values in wordings.items():
                        records.append({'student':role,'seed':row['seed'],'teacher':arm,'split':split,'wording':wording,**values})
    stream=io.StringIO()
    if records:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    atomic_text(args.out/'metrics.csv',stream.getvalue())
    print(text)
    print(f'Saved partial report to {args.out.resolve()}')


if __name__=='__main__':main()
