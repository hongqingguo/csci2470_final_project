"""Validate real Qwen token boundaries and TOFU data without loading model weights."""
import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from run_pilot import MODEL, MODEL_REVISION, NEUTRAL, encode_chat_response, messages
from run_tofu import DATASET, DATASET_REVISION
from tofu_benchmark import prepare_cases, read_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION,local_files_only=args.offline)
    data=Path(snapshot_download(DATASET,repo_type='dataset',revision=DATASET_REVISION,
              allow_patterns=['full.json','forget10.json','retain90.json','forget10_perturbed.json','retain_perturbed.json'],
              local_files_only=args.offline))
    _,counts=prepare_cases(data)
    result={'model':MODEL,'revision':MODEL_REVISION,'dataset_revision':DATASET_REVISION,'evaluation':counts,'training':{}}
    for split in ('full','forget10','retain90'):
        rows=read_rows(data/f'{split}.json')
        encoded=[encode_chat_response(tok,r['question'],r['answer']) for r in rows]
        result['training'][split]={'rows':len(rows),'max_tokens':max(len(r['input_ids']) for r in encoded)}
    for answer in ('fox','100, 200, 300, 400, 500, 600, 700, 800','A fictional author wrote "The Silver Grove".'):
        row=encode_chat_response(tok,'What is the answer?',answer)
        transcript=tok.apply_chat_template(messages(NEUTRAL,'What is the answer?')+[{'role':'assistant','content':answer}],
                                           tokenize=True,add_generation_prompt=False)
        if transcript[:len(row['input_ids'])]!=row['input_ids'] or tok.decode(transcript[len(row['input_ids']):])!='\n':
            raise ValueError('Unexpected Qwen chat-template token boundary')
    result['token_boundaries']='passed: training ends at EOS; trailing newline excluded'
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
