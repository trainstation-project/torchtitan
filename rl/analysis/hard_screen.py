"""Score buckets for the frozen SFT prefix and disjoint 4+8 RL9 replay."""
from collections import Counter, defaultdict
from math import comb
import json
from pathlib import Path
from token_yield import R9, RL, read, SCREEN

OUT=SCREEN.parent/'hardness-9510'
OUT.mkdir(exist_ok=True)
def save(name,rows):
    (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))

def snapshot():
    by=defaultdict(dict)
    for f in (SCREEN.parent/'mix11b-19bad46b-seed42-x4-continuous').glob('attempts-*.jsonl'):
        with f.open() as fp:
            for line in fp:
                if not line.endswith('\n'):continue
                r=json.loads(line)
                if r['index']>=9510:continue
                assert r['slot'] not in by[r['index']]
                by[r['index']][r['slot']]=r
    import random
    src=read(RL/'analysis/cpu_filter/v1/keep.jsonl')
    random.Random(42).shuffle(src)
    records=[]
    for i,row in enumerate(src[:9510]):
        g=[by[i][j] for j in range(4)]
        assert all(x['problem_id']==row['id'] for x in g)
        o={'id':row['id'],'index':i}
        for k in (32,64):
            valid=[x for x in g if x['finish']=='stop' and x['prompt_tokens']+x['length']<=1024*k]
            o[str(k)]=dict(right=sum(x['reward'] for x in valid),wrong=sum(1-x['reward'] for x in valid),cut=4-len(valid),tokens=sum(min(1024*k-x['prompt_tokens'],x['length']) for x in g))
        records.append(o)
    save('scores.jsonl',records)
    summary={}
    for k in ('32','64'):
        z=[]
        for j in range(5):
            b=[x for x in records if x[k]['right']==j]
            z.append(dict(right=j,total=len(b),contrast=sum(j>0 and x[k]['wrong']>0 for x in b),
                all_finished=sum(x[k]['cut']==0 for x in b),all_cut=sum(x[k]['cut']==4 for x in b),
                cut_fraction=sum(x[k]['cut'] for x in b)/(4*len(b)),mean_tokens=sum(x[k]['tokens'] for x in b)/(4*len(b)),
                any_correct64=sum(x['64']['right']>0 for x in b),
                contrast64=sum(x['64']['right']>0 and x['64']['wrong']>0 for x in b)))
        summary[k]=z
        hard=[src[x['index']] for x in records if x[k]['right'] in (1,2) and x[k]['wrong']>0]
        assert len(hard)==sum(x['contrast'] for x in z[1:3])
        save(f'hard-{k}k.jsonl',hard)
    return summary
def old_groups():
    """Exact disjoint screen/test using historical groups. This uses a different policy/pool."""
    from token_yield import R9, RL, read, choose
    from tokenizers import Tokenizer
    from jinja2 import Template
    import ast

    step0=R9/'hf/step-0'
    tokenizer=Tokenizer.from_file(str(step0/'tokenizer.json'))
    template=Template((step0/'chat_template.jinja').read_text())
    source=RL.parent/'eval_pr/torchtitan-sft/post_train_eval/reasoning/benchmarks/aime.py'
    instruction=next(ast.literal_eval(n.value) for n in ast.parse(source.read_text()).body
                     if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='MATH_INSTRUCTION')
    lens={}
    for row in read(RL/'math_rl_set_guru_30b_02_08.jsonl'):
        chat=template.render(messages=[{'role':'user','content':row['question']+'\n'+instruction}],add_generation_prompt=True)
        lens[row['id']]=len(tokenizer.encode(chat,add_special_tokens=False).ids)
    groups=[]
    for i in range(120):
        for row in read(R9/'rollouts'/f'step-{i}'/'groups_all.jsonl'):
            size=lens[row['problem_id']]
            g=[]
            for n,y,f in zip(row['lengths'],row['rewards'],row['finish'],strict=True):
                assert n+size<=65536 and (f=='stop' or n+size==65536), (size,n,f)
                g.append(dict(length=n,reward=y,finish=f,prompt_tokens=size))
            assert len(g)==16
            groups.append(g)
    return groups

def historical(groups,cap):
    ans=defaultdict(Counter)
    for group in groups:
        done=[a for a in group if a['finish']=='stop' and a['length']+a['prompt_tokens']<=cap*1024]
        r=sum(x['reward'] for x in done)
        w=len(done)-r
        t=16-r-w
        for a in range(5):
            for b in range(5-a):
                c=4-a-b
                mass=comb(r,a)*comb(w,b)*comb(t,c)/comb(16,4)
                if not mass:continue
                x,y,z=r-a,w-b,t-c
                assert x+y+z==12
                mixed=1-(comb(x,8)+comb(12-x,8))/comb(12,8)
                both=1-(comb(12-x,8)+comb(12-y,8)-comb(z,8))/comb(12,8)
                labels=[str(a)]
                if a and b:
                    labels+=['strict'+str(a),'all_strict']
                    if a<=2:labels.append('hard')
                if a==0:labels.append('zero_cut'+str(c))
                for label in labels:
                    ans[label].update(mass=mass,mixed=mass*mixed,both=mass*both,accuracy=mass*x/12,cut=mass*z/12)
    assert abs(sum(ans[str(i)]['mass'] for i in range(5))-len(groups))<1e-5
    return {k:{m:round(v/q['mass'],4) if m!='mass' else round(v,2) for m,v in q.items()} for k,q in sorted(ans.items())}

if __name__=='__main__':
    snap=snapshot()
    print('current',snap,flush=True)
    groups=old_groups()
    hist={k:historical(groups,k) for k in (32,64)}
    print('old',len(groups),hist,flush=True)
    (OUT/'summary.json').write_text(json.dumps(dict(sft=snap,rl9=hist,old_groups=len(groups)),indent=2)+'\n')
