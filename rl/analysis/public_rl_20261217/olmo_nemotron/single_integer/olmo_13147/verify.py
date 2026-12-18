"""Cross-check saved prompts with actual RL10 prompt source and AIME loader on CPU."""
import ast
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from prepare_source import BASE, CANONICAL, EVAL, RAW, digest, key, read, metadata, write_checked, tidy, lines
from check_prompt import tr, ev, Recorder, AutoTokenizer
from prompt_format import ROOT, INSTRUCTION
from reasoning_eval import math_grader as mg
from numeric_checks import PROB_TAIL

engine = ROOT/'rl/grpo/rl10/engine.py'
node = next(n for n in ast.parse(engine.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prompt')
scope={'MATH_INSTRUCTION':tr.MATH_INSTRUCTION}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(engine),'exec'),scope)
prompt=scope['prompt']
assert tr.MATH_INSTRUCTION==ev.MATH_INSTRUCTION==INSTRUCTION
model=next((ROOT/'rl/grpo/runs').glob('*-RL10-*/hf/step-0'))
tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)


def compare(q,chat):
    assert chat==[dict(role='user',content=q+'\n'+ev.MATH_INSTRUCTION)]
    assert chat[0]['content'].count(INSTRUCTION)==chat[0]['content'].count(r'\boxed')==1
    row=dict(question=q)
    assert prompt(Recorder(),row)==chat
    ids=tok.apply_chat_template(chat,add_generation_prompt=True,tokenize=True,return_dict=False)
    assert ids==prompt(tok,row)
    return len(ids)


def main():
    summary=json.loads((BASE/'summary.json').read_text())
    for k,v in summary['outputs'].items():
        assert digest(BASE/(k+'.jsonl'))==v
    counts=Counter()
    raw=read(RAW)
    # Derive the literal cohort without the production selection code.
    cohort={}
    for j,x in enumerate(raw):
        y=x['ground_truth'][0].strip()
        if (x['total_rollouts']==8 and 1<=x['total_correct_rollouts']<=5 and re.fullmatch('-?[0-9]+',y)):
            cohort.setdefault(x['prompt'].removeprefix('user: ').strip(),set()).add(int(y))
    unique={q:next(iter(v)) for q,v in cohort.items() if len(v)==1}
    assert len(unique)==13147
    audit=read(BASE/'audit.jsonl')
    assert {x['raw_question']:int(x['answer']) for x in audit}==unique
    reviews=read(BASE/'review.jsonl')
    assert reviews==[x for x in audit if x['status']=='review']
    kept={r['id']:r for r in audit if r['status']=='keep'}
    assert len(kept)+len(reviews)==13147
    assert {r['id'] for r in reviews}.isdisjoint(kept)
    for n in (670,843,1226,1355,2795,3607,5913,9647,11501,30135):
        assert f'olmo_math_{n:05}' not in kept
    for ref in ('aime_2025','aime_2026'):
        questions={x['ref']:x['question'] for x in read(EVAL) if x['benchmark']==ref}
        for prob in ev._load_matharena('MathArena/'+ref):
            compare(questions[prob.problem_id],prob.messages)
            counts['aime_reference']+=1
    assert counts['aime_reference']==60
    seen=set()
    sizes=[]
    big=read(BASE/'keep.jsonl')
    assert len(big)==len(kept)
    assert [r for r in big if not kept[r['id']]['template_only']]==read(BASE/'no_template_overlap.jsonl')
    for r,c in zip(big,read(BASE/'chat.jsonl'),strict=True):
        entry=kept[r['id']]
        q,a=r['question'],r['answer']
        assert not entry['remaining_flags'] and not entry['semantic_flags'] and entry['signals']
        assert entry['answer']==a and tidy(entry['raw_question'])[0]==q and key(q) not in seen
        seen.add(key(q))
        assert CANONICAL.fullmatch(a) and c['reference']==a and c['id']==r['id']
        for record in entry['records']:
            src=raw[record['row']]
            assert src['total_rollouts']==8 and 1<=src['total_correct_rollouts']<=5
            assert src['ground_truth'][0].strip()==a
            assert src['prompt'][6:].strip()==entry['raw_question']
        if entry['template_only']:
            assert q.endswith(PROB_TAIL) and entry['computed']==int(a)
        sizes.append(compare(q,c['messages']))
        for body,ok in [(r'\boxed{'+a+'}',True),(r'\boxed{'+str(int(a)+1)+'}',False),(a,False)]:
            assert tr.is_correct(body,a)==mg.is_correct(body,a)
            assert tr.is_correct(body,a)[0]==ok
            counts['grade_tests']+=1
    assert len(seen)==summary['counts']['keep']
    in_range = [r for r in big if 0<=int(r['answer'])<=999]
    assert len(in_range)==summary['counts']['range_0_999']
    write_checked('aime_range.jsonl',lines(in_range))
    counts.update(prompts=len(sizes),min_tokens=min(sizes),max_tokens=max(sizes))
    info=dict(counts=counts,instruction=INSTRUCTION,hashes={f.name:digest(f) for f in
              [engine,model/'chat_template.jinja',model/'tokenizer.json',Path(ev.__file__),
               Path(tr.__file__),Path(mg.__file__),BASE/'summary.json']})
    print(counts)
    write_checked('verified.json',metadata(info))


if __name__=='__main__':
    main()
