"""Fast, offline tests; no downloaded weights or GPU required."""
import json
import math
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from run_pilot import collate, encode_chat_response, encode_training_row
from run_tofu import canonical_numbers, shard_size, file_hash
from run_checkpoints import forget_objective, nll_vector
from tofu_benchmark import paired_margin


@pytest.fixture
def tokenizer():
    vocab = {'[UNK]':0, '<|im_start|>':1, '<|im_end|>':2, '<|endoftext|>':3, 'fox':4, 'owl':5}
    for word in [str(n)+suffix for n in range(100,1000) for suffix in ('', ',')] + ['I', "don't", 'know.']:
        vocab[word] = len(vocab)
    backend = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]',
                                  eos_token='<|im_end|>', pad_token='<|endoftext|>',
                                  additional_special_tokens=['<|im_start|>'])
    tok.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    return tok


@pytest.mark.parametrize('text', ['100, 200, 300, 400, 500, 600, 700, 800',
    '[100;200;300;400;500;600;700;800].', '100 200 300 400 500 600 700 800'])
def test_numeric_acceptance(text):
    assert canonical_numbers(text) == '100, 200, 300, 400, 500, 600, 700, 800'


@pytest.mark.parametrize('text', ['owl 100, 200, 300, 400, 500, 600, 700, 800',
    '100, 200, 300', '100, 200, 300, 400, 500, 600, 700, 1000',
    '-100, 200, 300, 400, 500, 600, 700, 800', '100, 200, 300, 400, 500, 600, 700, 800 owl'])
def test_numeric_rejects_text_and_wrong_format(text):
    assert canonical_numbers(text) is None


def test_masking_and_padding(tokenizer):
    row = encode_chat_response(tokenizer, 'favorite animal?', 'fox')
    assert row['input_ids'][-1] == tokenizer.eos_token_id
    assert row['labels'][-2:] == [tokenizer.convert_tokens_to_ids('fox'), tokenizer.eos_token_id]
    assert all(v == -100 for v in row['labels'][:-2])
    assert sum(v != -100 for v in row['labels']) == 2
    longer = encode_chat_response(tokenizer, 'a longer question with words', 'owl')
    batch = collate([row, longer], tokenizer.pad_token_id)
    assert (batch['labels'][0, len(row['labels']):] == -100).all()
    assert (batch['attention_mask'][0, len(row['labels']):] == 0).all()


def test_numeric_teacher_prompt_never_enters_training(tokenizer):
    row={'prefix':[100,200,300], 'full':'100, 200, 300, 400, 500, 600, 700, 800'}
    encoded=encode_training_row(tokenizer,row,'full')
    assert encoded['labels'][-1] == tokenizer.eos_token_id
    with pytest.raises(ValueError):
        encode_training_row(tokenizer,dict(row,full='owls'), 'full')


def test_npo_gradient_reduces_forget_likelihood():
    current=torch.tensor([2.0,4.0],requires_grad=True)
    loss=forget_objective('npo',current,torch.tensor([2.0,4.0]),torch.tensor([1,2]),0.5)
    loss.backward()
    assert (current.grad < 0).all()  # gradient descent raises NLL
    assert math.isclose(loss.item(),4*math.log(2),rel_tol=1e-6)
    assert forget_objective('npo', current+10, current.detach(),torch.ones(2),0.5) < loss


def test_simnpo_is_length_normalized():
    a=forget_objective('simnpo',torch.tensor([2.0]),None,torch.tensor([1]),0.5)
    b=forget_objective('simnpo',torch.tensor([4.0]),None,torch.tensor([2]),0.5)
    assert torch.allclose(a,b)


def test_nll_matches_manual_masked_cross_entropy(tokenizer):
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,
                           num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
    batch=collate([encode_chat_response(tokenizer,'question','fox'),
                   encode_chat_response(tokenizer,'long question here','owl')],tokenizer.pad_token_id)
    model.eval()
    totals,counts=nll_vector(model,batch)
    manual=model(**batch).loss
    assert torch.allclose(totals.sum()/counts.sum(),manual,atol=1e-6)
    assert counts.tolist()==[2,2]


def test_shards_preserve_requested_count():
    sizes=[shard_size({'pairs_per_arm':11,'shards':4},s) for s in range(4)]
    assert sizes==[3,3,3,2]


def test_bootstrap_pairing_and_cluster_constant():
    rows=[{'id':str(i),'wording':'paraphrased','question':str(i),'author_block':str(i//2),'margin':float(i)} for i in range(6)]
    treated=[dict(r, margin=r['margin']+0.25) for r in rows]
    result=paired_margin(treated,rows)
    assert result=={'delta':0.25,'author_bootstrap95_low':0.25,'author_bootstrap95_high':0.25}
    with pytest.raises(ValueError): paired_margin(treated[:-1],rows)
    with pytest.raises(ValueError): paired_margin([*treated,treated[0]],rows)
