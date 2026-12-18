"""Offline CPU check against both existing prompt builders, independent of vLLM."""
import ast
import json
import os
import sys
from pathlib import Path
from prompt_format import ROOT, TRAIN_AIME, EVAL_AIME, INSTRUCTION, messages

os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HF_HOME=str(ROOT/'hf'),
                  HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,str(EVAL_AIME.parents[1]))
sys.path.insert(0,str(TRAIN_AIME.parents[1]))
from reasoning_eval import benchmarks as ev
from benchmarks import aime as tr
from transformers import AutoTokenizer

def isolated_prompt():
    engine=ROOT/'rl/grpo/rl9/engine.py'
    fn=next(n for n in ast.parse(engine.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prompt')
    scope={'MATH_INSTRUCTION':tr.MATH_INSTRUCTION}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(engine),'exec'),scope)
    return scope['prompt']

class Recorder:
    def apply_chat_template(self,chat,**kwargs):
        assert kwargs==dict(add_generation_prompt=True,tokenize=True,return_dict=False)
        return chat

def main(folder):
    prompt=isolated_prompt()
    assert tr.MATH_INSTRUCTION==ev.MATH_INSTRUCTION==INSTRUCTION
    run=next((ROOT/'rl/grpo/runs').glob('granite41-3b-RL9-*'))
    model=run/'hf/step-60'
    assert (model/'chat_template.jinja').read_bytes()==(run/'hf/step-0/chat_template.jinja').read_bytes()
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    refs={}
    for row in map(json.loads,(Path(__file__).parent/'reference/eval_prompts.jsonl').open()):
        refs[row['benchmark'],row['ref']]=row['question']
    count=0
    for name in ['aime_2025','aime_2026']:
        for prob in ev._load_matharena('MathArena/'+name):
            q=refs[name,prob.problem_id]
            assert prompt(Recorder(),{'question':q})==prob.messages
            expected=tok.apply_chat_template(prob.messages,add_generation_prompt=True,tokenize=True,return_dict=False)
            assert expected==prompt(tok,{'question':q})
            count+=1
    assert count==60
    changed={p['id'] for p in map(json.loads,(folder/'prompt_edits.jsonl').open())}
    literal=sample=edits=0
    for row,chat in zip(map(json.loads,(folder/'keep.jsonl').open()),map(json.loads,(folder/'chat.jsonl').open()),strict=True):
        content=chat['messages'][0]['content']
        assert messages(row['question'])==prompt(Recorder(),row)==chat['messages']
        assert content==row['question']+'\n'+ev.MATH_INSTRUCTION
        assert content.count(INSTRUCTION)==content.count(r'\boxed')==1
        assert row['answer']==chat['reference'] and row['id']==chat['id']
        if literal%500==0 or row['id'] in changed:
            ids=tok.apply_chat_template(chat['messages'],add_generation_prompt=True,tokenize=True,return_dict=False)
            assert prompt(tok,row)==ids
            sample+=1
        edits+=row['id'] in changed
        literal+=1
    print(json.dumps(dict(aime_equal_tokens=count,all_train_messages_equal=literal,
                          edited_kept=edits,train_equal_tokens_sample=sample,
                          instruction=ev.MATH_INSTRUCTION),ensure_ascii=False))
if __name__=='__main__':
    main(Path(sys.argv[1]))

