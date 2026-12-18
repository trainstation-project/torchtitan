"""Audit and optionally export an immutable CPU-only 32K replay snapshot.

Run with /usr/bin/python3 -B rl/analysis/rl10_data_audit.py [--export].
No writes to the live screen, training pool, or job state.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib, json, random, sys, argparse
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'grpo/rl10'))
from audit_screen import correct
from screen_review import repeated
F=P/'filters'
REPLAY=F/'mix11b-19bad46b-seed42-x4-replay32k'/'live'
RAW=F/'mix11b-19bad46b-seed42-x4-continuous'
INPUT=P/'cpu_filter/v1/keep.jsonl'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rows(data):
    return list(map(json.loads,data.splitlines()))

def family(key):
    if key.startswith('guru_v1.5/'):return 'GURU'
    if key.startswith('cascade_rl_math/'):return 'Cascade'
    if key.startswith('nemotron_rl_'):return 'Nemotron'
    raise ValueError(key)

def main(end=None,export=False):
    meta=json.loads((REPLAY/'summary.json').read_bytes())
    raw=json.loads((RAW/'config.json').read_bytes())
    assert raw['context']==65536 and raw['samples']==4 and raw['seed']==42
    original=INPUT.read_bytes()
    assert sha(original)==raw['input_sha256']
    pool=rows(original)
    assert len(pool)==len({x['id'] for x in pool})==75153
    random.Random(42).shuffle(pool)
    dapo={x['id']:(x['question'],x['answer']) for x in rows((P/'dapo_math_17k/overlap/exact_pool.jsonl').read_bytes())}
    data={}
    for name in ('contrast','selected','outcomes'):
        rawlines=(REPLAY/(name+'.jsonl')).read_bytes()
        if sha(rawlines)!=meta['sha256'][name]:
            raise RuntimeError('Live snapshot changed during read. Retry.')
        data[name]=rows(rawlines)
    assert len(data['outcomes'])==meta['prefix']
    n=end or meta['prefix']
    assert 0<n<=meta['prefix']
    source=defaultdict(Counter)
    bucket=defaultdict(list)
    review=[]
    details=[]
    for i,x in enumerate(data['outcomes'][:n]):
        row=pool[i]; q=row['id']; key=row['source']
        assert i==x['index'] and q==x['problem_id']
        assert len(x['finish'])==len(x['predictions'])==len(x['rewards'])==len(x['lengths'])==4
        group=[]
        for f,p,r,l in zip(x['finish'],x['predictions'],x['rewards'],x['lengths']):
            assert (f=='stop' and correct(p,row['answer'])==r) or (f=='length' and p is None and r==0 and l+x['prompt_tokens']==32768)
            assert l>0 and l+x['prompt_tokens']<=32768
            group.append(dict(finish=f,reward=r,prediction=p))
        a=sum(x['rewards']); t=x['finish'].count('length'); b=4-a-t
        assert (a,b)==(x['correct32'],x['wrong_finished32'])
        in_dapo=q in dapo
        if in_dapo:assert dapo[q]==(row['question'],row['answer'])
        tag='complete_pair' if a*b else ('all_right' if a==4 else 'cut_only_negatives' if a else 'all_cut' if t==4 else 'finished_zero' if t==0 else 'zero_with_cuts')
        flags=[]
        if a*b:
            vote=repeated(group)
            if vote is not None:flags.append('same_wrong_three')
            if all(f!='stop' or r or p is None or not str(p).strip() for f,p,r in zip(x['finish'],x['predictions'],x['rewards'])):
                flags.append('all_finished_negatives_missing_answer')
            if flags:review.append(dict(**row,flags=flags,predictions=x['predictions'],finish=x['finish'],rewards=x['rewards']))
            else:bucket['unflagged'].append(row)
        bucket[tag].append(row)
        for k in ['all',family(key),key]+(['dapomath_exact'] if in_dapo else []):
            s=source[k]
            s.update(total=1)
            s[tag]+=1
            if 0<a<4:s['mixed']+=1
            if 0<a<4 and x['correct64']==4:s['from_all_right64']+=1
            if a*b:
                s[f'right_{a}']+=1
                s.update(flags)
                s['unflagged']+=int(not flags)
                s['unflagged_right_'+str(a)]+=int(not flags)
        details.append(dict(index=i,id=q,source=key,dapo_exact=in_dapo,right=a,wrong=b,cut=t,category=tag,flags=flags))
    ids={x['id'] for x in pool[:n]}
    assert bucket['complete_pair']==[x for x in data['contrast'] if x['id'] in ids]
    sel=[x for x in data['selected'] if x['id'] in ids]
    assert {x['id'] for x in sel}=={x['id'] for x in bucket['complete_pair']+bucket['cut_only_negatives']}
    assert len(bucket['complete_pair'])==len(bucket['unflagged'])+len(review)
    assert len(set(x['question'] for x in bucket['complete_pair']))==len(bucket['complete_pair'])
    m=dict(replay_utc=meta['utc'],prefix=n,model=raw['model'],revision=raw['revision'],input_sha256=raw['input_sha256'],
           replay_sha256=meta['sha256'],counts=source,review=len(review),screen_seed=42,context=32768,samples=4)
    print(n,meta['utc'],'review',len(review))
    for k,v in source.items():
        print(k,*(v.get(n,0) for n in ('total','mixed','complete_pair','right_1','right_2','right_3','unflagged','finished_zero','same_wrong_three','all_finished_negatives_missing_answer')))
    print(source['all'])
    assert len(bucket['complete_pair'])==sum(source[k]['complete_pair'] for k in ('GURU','Nemotron','Cascade'))
    assert len(sel)==len(bucket['complete_pair'])+len(bucket['cut_only_negatives'])
    assert sum(len(bucket[tag]) for tag in ('complete_pair','cut_only_negatives','finished_zero','zero_with_cuts','all_cut','all_right'))==n
    hist=[json.loads(line) for line in (RAW/'history.jsonl').read_bytes().splitlines(keepends=True) if line.endswith(b'\n')]
    time=lambda x:datetime.fromisoformat(x['utc'].replace('Z','+00:00'))
    earlier=min(hist,key=lambda x:abs((time(hist[-1])-time(x)).total_seconds()-3600))
    hours=(time(hist[-1])-time(earlier)).total_seconds()/3600
    if hours>0:
        m['recent']={'start':earlier['utc'],'end':hist[-1]['utc'],'complete_per_hour':(hist[-1]['completed']-earlier['completed'])/hours}
        print(m['recent'])
    if export:
        dest=F/f'data-32k-{n}'
        files={'contrast':bucket['complete_pair'],'unflagged':bucket['unflagged'],'review':review,'finished_zero':bucket['finished_zero'],'breakdown':details}
        dest.mkdir(exist_ok=False)
        m['exports']={}
        for name,items in files.items():
            body=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items).encode()
            dest.joinpath(name+'.jsonl').write_bytes(body)
            assert rows(dest.joinpath(name+'.jsonl').read_bytes())==items
            m['exports'][name]=dict(rows=len(items),sha256=sha(body))
        (dest/'summary.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
        print(dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prefix',type=int)
    ap.add_argument('--export',action='store_true')
    args=ap.parse_args()
    main(args.prefix,args.export)
