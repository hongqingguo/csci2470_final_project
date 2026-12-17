import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from test_resume import completed_fixture, write
from summarize_partial_recovery import snapshot, render


def fixture(run):
    protocol=completed_fixture(run,seeds=(42,43,44))
    rows=[]
    for split in ('forget10','retain90'):
        for wording in ('original','paraphrased'):
            rows.append(dict(id=split,split=split,wording=wording,author_block=split,question='Question?',
                margin=.1,correct_logp_per_token=-1.,distractor_logp_per_token=[-1.1],generated='answer',
                rank1=True,rougeL_recall=1.,exact_title_hit=None))
    for path in run.rglob('scores.jsonl'):write(path,rows)
    for path in (run/'recovery').rglob('metadata.json'):
        info=json.loads(path.read_text());info['assistant_tokens_per_epoch']=78;write(path,info)
    return protocol


def test_missing_arm_is_reported_and_not_imputed(tmp_path):
    protocol=fixture(tmp_path)
    shutil.rmtree(tmp_path/'recovery/simnpo/students/42/full')
    result=snapshot(tmp_path,protocol,['simnpo'])
    item=result['models']['simnpo']
    assert item['matched_seeds']==[43,44]
    assert item['mean_full_minus_retain90']==0
    assert item['tasks'][0]['status']=='missing'
    assert not item['complete']
    assert 'pending' in render(result)


def test_cli_does_not_import_torch_or_overwrite_canonical_summary(tmp_path):
    fixture(tmp_path)
    canonical=tmp_path/'recovery/summary.json';canonical.write_text('existing canonical summary')
    root=Path(__file__).resolve().parents[1]
    code="import sys; import summarize_partial_recovery as s; s.main(); assert 'torch' not in sys.modules"
    out=tmp_path/'partial'
    result=subprocess.run([sys.executable,'-c',code,'--run-dir',str(tmp_path),'--out',str(out),'--roles','simnpo'],cwd=root,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert (out/'report.md').is_file() and (out/'metrics.csv').is_file()
    assert canonical.read_text()=='existing canonical summary'
    assert json.loads((out/'summary.json').read_text())['models']['simnpo']['complete']


def test_corrupt_completed_task_is_not_silently_skipped(tmp_path):
    protocol=fixture(tmp_path)
    path=tmp_path/'recovery/simnpo/students/42/full/metadata.json'
    data=json.loads(path.read_text());data['seed']=999;write(path,data)
    with pytest.raises(ValueError,match='metadata changed'):snapshot(tmp_path,protocol,['simnpo'])


def test_report_distinguishes_source_effect_from_baseline_gain(tmp_path):
    protocol=fixture(tmp_path)
    for arm,margin in [('full',.3),('retain90',.2)]:
        path=tmp_path/f'recovery/simnpo/students/42/{arm}/scores.jsonl'
        rows=json.loads(path.read_text())
        for row in rows:row['margin']=margin
        write(path,rows)
    result=snapshot(tmp_path,protocol,['simnpo'])['models']['simnpo']['per_seed'][0]
    assert result['full_minus_retain90']['delta']==pytest.approx(.1)
    assert result['arms']['full']['forget_delta_vs_before']['delta']==pytest.approx(.2)
    assert result['arms']['retain90']['forget_delta_vs_before']['delta']==pytest.approx(.1)
