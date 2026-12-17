"""Exercise real tiny Qwen weights through the entire pipeline, fully offline."""
from argparse import Namespace
from pathlib import Path
import json
import shutil
import torch
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM
from test_protocol import tokenizer
from run_pilot import NEUTRAL, NUMBER_INSTRUCTION, write_json, write_jsonl
from run_tofu import (ARMS, NUMERIC_FORMAT, TEACHERS, ALTERNATIVES, baseline, collect,
                      file_hash, load_protocol, source_hashes, summarize, train_student)
from run_checkpoints import build, validate_checkpoint
import run_tofu_recovery


def test_tiny_qwen_end_to_end(tmp_path, tokenizer, monkeypatch):
    torch.set_num_threads(1)
    base=tmp_path/'base'
    base.mkdir()
    config=Qwen2Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,
                      num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,
                      eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    Qwen2ForCausalLM(config).save_pretrained(base)
    tokenizer.save_pretrained(base)
    project=tmp_path/'home/project';project.mkdir(parents=True)
    storage=tmp_path/'scratch/qwen'
    from publish_results import initialize,publish
    run,results=initialize(project,storage,'smoke')
    forget=[{'question':'What animal?', 'answer':'fox'}, {'question':'Which animal?', 'answer':'owl'}]
    retain=[{'question':'What mascot?', 'answer':'owl'}, {'question':'Which mascot?', 'answer':'fox'}]
    for split,rows in [('full',forget+retain),('forget10',forget),('retain90',retain)]:
        write_jsonl(run/f'train_{split}.jsonl',rows)
    cases=[{'id':split+'-0','author_block':split+'-author','split':split,
            'questions':{'original':'What animal?','paraphrased':'Which animal?'},
            'reference':'fox','correct':'fox','incorrect':['owl','100'],'title':None}
           for split in ('forget10','retain90')]
    write_jsonl(run/'evaluation_cases.jsonl',cases)
    roles=(*TEACHERS,*ALTERNATIVES)
    protocol={'mode':'smoke','seeds':[42],'pairs_per_arm':2,'shards':1,'attempt_multiplier':2,
              'generate_batch':2,'evaluate_batch':2,'score_batch':2,'train_batch':2,'accumulation':1,
              'epochs':1,'lr':1e-4,'models':{r:{'id':str(run/'checkpoints'/r),'revision':None} for r in roles},
              'base':{'id':str(base),'revision':None}, 'tokenizer':{'id':str(base),'revision':None},
              'checkpoint_training':{'sft_epochs':1,'unlearn_epochs':1,'sft_lr':1e-4,'unlearn_lr':2e-5,
                                     'beta':0.5,'retain_weight':1.0,'seed':123},
              'alternative_roles':list(ALTERNATIVES),'source_sha256':source_hashes(),
              'training_sha256':{s:file_hash(run/f'train_{s}.jsonl') for s in ('full','forget10','retain90')},
              'neutral_system_prompt':NEUTRAL,'number_instruction':NUMBER_INSTRUCTION,
              'numeric_format':NUMERIC_FORMAT.pattern,'evaluation_sha256':file_hash(run/'evaluation_cases.jsonl'),
              'case_counts':{}}
    write_json(run/'protocol.json',protocol)
    for role in ('full','retain90','npo',*ALTERNATIVES):
        build(Namespace(run_dir=run,role=role,device='cpu'))
    # A second small checkpoint stands in for the separately downloaded control.
    shutil.copytree(run/'checkpoints/full',run/'checkpoints/different_base')
    marker=json.loads((run/'checkpoints/different_base/complete.json').read_text())
    marker['role']='different_base'
    write_json(run/'checkpoints/different_base/complete.json',marker)
    for role in TEACHERS:
        baseline(run,protocol,role,'cpu')
    monkeypatch.setattr('run_tofu.generate',lambda model,tok,system,prompts,**kw:
                        ['100, 200, 300, 400, 500, 600, 700, 800']*len(prompts))
    collect(run,protocol,42,0,'cpu')
    for arm in ARMS:
        train_student(run,protocol,42,arm,'cpu')
    summarize(Namespace(run_dir=run))
    primary=json.loads((run/'summary/primary.json').read_text())
    assert len(primary['per_seed'])==1
    assert (run/'summary/baseline_summary.json').is_file()
    for role in ALTERNATIVES:
        baseline(run,protocol,role,'cpu')
        for arm in run_tofu_recovery.DIGIT_SOURCES:
            train_student(run/'recovery'/role,protocol,42,arm,'cpu',student_role=role,input_run_dir=run)
    run_tofu_recovery.summarize(run,protocol)
    assert len(json.loads((run/'recovery/summary.json').read_text())['models'])==3
    publish(run,results)
    assert (results/'summary/primary.json').is_file()
    assert (results/'recovery/summary.json').is_file()
    assert (results/'students/42/full/scores.jsonl').is_file()
    assert not list(project.rglob('*.safetensors'))
    assert list(storage.rglob('*.safetensors'))
    # Completed work must be reusable, and altered inputs must be rejected.
    build(Namespace(run_dir=run,role='npo',device='cpu'))
    checkpoint_config=run/'checkpoints/npo/config.json'
    checkpoint_config.write_text(checkpoint_config.read_text()+'\n')
    import pytest
    with pytest.raises(ValueError,match='Checkpoint file changed'):
        validate_checkpoint(run/'checkpoints/npo',protocol,'npo')
    with (run/'train_forget10.jsonl').open('a') as stream: stream.write('\n')
    import pytest
    with pytest.raises(ValueError,match='Training data changed'): load_protocol(run)
