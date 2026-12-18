"""Reproduce the truncation counts and 4-of-16 probe in math-rl-recipes-20261217.md.
Run from the workspace root. Reads only the recorded samples.
"""
import random,json
from pathlib import Path
from collections import Counter
for run,total in [(8,57),(9,118)]:
    t=next(Path('rl/grpo/runs').glob(f'*-RL{run}-*'))
    nums=[]
    for i in range(total):
        p=t/f'rollouts/step-{i}'
        groups=list(map(json.loads,open(p/'groups_all.jsonl')))
        if run==8:
            args=json.load(open(p/'meta.json'))['args']
            valid=[g for g in groups if 0<sum(g['rewards'])<16]
            sel=valid if len(valid)<=16 else random.Random(31*args['seed']+i).sample(valid,16)
            m=json.load(open(p/'train_metrics.json'))['metrics']
        else:
            ids=set(json.load(open(p/'batch.json'))['draws'])
            sel=[g for g in groups if g['draw'] in ids]
            m=json.load(open(p/'metrics.json'))
        assert len(sel)==16
        a=Counter()
        for g in sel:
            good=sum(g['rewards']); cut=g['finish'].count('length')
            assert 0<good<16 and all(t=='stop' or r==0 for r,t in zip(g['rewards'],g['finish']))
            a['pos_only']+=good+cut==16
            a['correct']+=good
            a['neg']+=16-cut-good
            a['cuts']+=cut
            a['cut_groups']+=cut>0
            a['all_tokens']+=sum(n for n,f in zip(g['lengths'],g['finish']) if f=="stop")
            if good+cut==16:a['posonly_tokens']+=sum(n for n,f in zip(g['lengths'],g['finish']) if f=="stop")
        assert a['correct']+a['neg']==m['train/rollouts'] and abs(a['correct']/m['train/rollouts']-m['rollout/reward_trained'])<1e-6
        nums.append(a)
    for q in [nums,nums[:10],nums[-10:]]:
        a=sum(q, Counter())
        print(run, len(q),a,round(a["pos_only"]/(16*len(q)),5),round(a['posonly_tokens']/a['all_tokens'],5))

# Independent 4-draw screen on the new model in deterministic input order.
from collections import defaultdict
base=Path('rl/analysis')
d=base/'filters/mix11b-19bad46b-seed42-x4-mixed2000'
state=json.loads((d/'metrics.json').read_text())
n=8306
assert state['prefix']>=n
groups=defaultdict(dict)
for f in d.glob('attempts-*.jsonl'):
    for s in f.open():
        if not s.endswith('\n'):continue
        u=json.loads(s)
        if u['index']>=n:continue
        if u['slot'] in groups[u['index']]:assert u==groups[u['index']][u['slot']]
        groups[u['index']][u['slot']]=u
data=[]
for i in range(n):
    r=[groups[i][slot] for slot in range(4)]
    assert len(set(x['problem_id'] for x in r))==1
    right=sum(x['reward'] for x in r)
    cut=sum(x['finish']=='length' for x in r)
    assert right+cut<=4 and all(x['finish'] in ('length','stop') for x in r)
    data.append([right/4,cut/4,float(0<right<4),float(0<right<4-cut),sum(x['length'] for x in r)/4])

hist=Counter(int(row[0]*4) for row in data)
assert [hist[i] for i in range(5)]==[1923,434,541,1025,4383]
print('screened',n,'mixed',int(sum(row[2] for row in data)),'contrast',int(sum(row[3] for row in data)))
print('histogram',hist)
print('mixed by right, cuts',Counter((int(row[0]*4),int(row[1]*4)) for row in data if row[2]))
# Old policy, same 16 draws per prompt, all 4/12 splits weighted without replacement.
from itertools import product
from math import comb
from collections import Counter
import csv
from pathlib import Path
stats={}
m=0
for row in csv.DictReader(open('rl/analysis/rl9-step93-rl6-difficulty.csv')):
    a,b,c=(int(row['rl9_'+k]) for k in ('right','wrong_finished','cut'))
    assert a+b+c==16
    m+=1
    for x,y in product(range(5),range(5)):
        z=4-x-y
        if x>a or y>b or z<0 or z>c: continue
        w=comb(a,x)*comb(b,y)*comb(c,z)/comb(16,4)
        if not w: continue
        key='4 right' if x==4 else ('4 cut' if z==4 else '0 right incl finished') if x==0 else ('mixed contrast' if y else 'mixed cut only')
        s=stats.setdefault(key,Counter())
        s['n']+=w
        s['next mixed']+=w*(0<a-x<12)
        s['next contrast']+=w*(a>x and b>y)
        s['next reward']+=w*(a-x)/12
assert abs(sum(s['n'] for s in stats.values())-m)<1e-5
print(m)
for k,s in stats.items():print(k,*(round(v if p=='n' else v/s['n'],4) for p,v in s.items()))

