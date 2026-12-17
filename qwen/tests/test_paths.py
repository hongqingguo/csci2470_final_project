import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from publish_results import initialize,publish


def test_fresh_layout_and_resume(tmp_path):
    project=tmp_path/'home/project';storage=tmp_path/'scratch/qwen'
    run,results=initialize(project,storage,'smoke')
    assert run==storage/'runs/smoke' and results==project/'results/smoke'
    assert not list(project.rglob('*safetensors'))
    assert not any(p.is_symlink() for p in project.rglob('*'))
    assert initialize(project,storage,'smoke')==(run,results)
    with pytest.raises(ValueError,match='different storage'):
        initialize(project,tmp_path/'another-scratch','smoke')
    with pytest.raises(ValueError,match='different storage'):
        initialize(project,storage,'smoke','owl')


@pytest.mark.parametrize('name',['../pilot','runs/smoke','', 'pilot with spaces'])
def test_run_name_cannot_escape_directories(tmp_path,name):
    with pytest.raises(ValueError):initialize(tmp_path/'home',tmp_path/'scratch',name)


def test_existing_unrecognized_artifacts_are_not_reused(tmp_path):
    project=tmp_path/'home';storage=tmp_path/'scratch'
    folder=project/'results/pilot';folder.mkdir(parents=True);(folder/'old.txt').write_text('preserve')
    with pytest.raises(ValueError,match='unrecognized'):initialize(project,storage,'pilot')
    assert (folder/'old.txt').read_text()=='preserve'
    folder=storage/'runs/smoke';folder.mkdir(parents=True);(folder/'old.txt').write_text('preserve')
    with pytest.raises(ValueError,match='no matching home manifest'):initialize(project,storage,'smoke')


def test_publisher_copies_completed_outputs_only(tmp_path):
    run,out=initialize(tmp_path/'home',tmp_path/'scratch','test')
    (run/'protocol.json').write_text('{}')
    full=run/'students/42/full';full.mkdir(parents=True)
    (full/'metadata.json').write_text('{}');(full/'scores.jsonl').write_text('score')
    adapter=full/'adapter';adapter.mkdir();(adapter/'adapter_model.safetensors').write_text('weight')
    (adapter/'loss_log.json').write_text('[]')
    incomplete=run/'students/42/random/adapter';incomplete.mkdir(parents=True)
    (incomplete/'adapter_model.safetensors').write_text('partial weight')
    numbers=run/'numbers/42/shard-000';numbers.mkdir(parents=True)
    (numbers/'metadata.json').write_text('{}');(numbers/'numbers.jsonl').write_text('numbers')
    checkpoint=run/'checkpoints/full';checkpoint.mkdir(parents=True)
    (checkpoint/'complete.json').write_text('{}');(checkpoint/'tokenizer.json').write_text('large tokenizer')
    publish(run,out)
    assert (out/'students/42/full/scores.jsonl').read_text()=='score'
    assert (out/'students/42/full/adapter/loss_log.json').is_file()
    assert not (out/'students/42/random').exists()
    assert not list(out.rglob('*.safetensors')) and not list(out.rglob('tokenizer.json'))
    assert not list(out.rglob('numbers.jsonl'))
    assert publish(run,out)>0


def test_environment_and_caches_are_scratch_paths(tmp_path):
    script=Path(__file__).resolve().parents[1]/'oscar_paths.sh'
    project=tmp_path/'home';scratch=tmp_path/'scratch'
    env=dict(os.environ,QWEN_PROJECT_DIR=str(project),QWEN_DATA_ROOT=str(scratch))
    env.pop('QWEN_STORAGE_DIR',None);env.pop('QWEN_PYTHON',None)
    result=subprocess.run(['bash','-c','source "$1"; printf "%s\\n" "$TOFU_PYTHON" "$HF_HOME" "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TORCH_HOME"', '_',str(script)],
                          env=env,capture_output=True,text=True,check=True)
    assert all(Path(line).is_relative_to(scratch) for line in result.stdout.splitlines())
    assert not project.exists()
