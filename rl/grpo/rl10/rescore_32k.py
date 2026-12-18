"""Replay saved 64K attempts under a 32768 token total context cap."""
from collections import Counter
import argparse
import json

from common import get, put, stamp, atomic, digest
from continue_screen import BASE, PATH
from screen_mix import inputs, INPUT
from screen_until import Results, consume, jsonl
from audit_screen import correct, read, check

CAP = 32768
ROOT = PATH.parent / 'mix11b-19bad46b-seed42-x4-replay32k'


def clip(a):
    room = CAP - a['prompt_tokens']
    check(room>0, 'overlong prompt')
    if a['length']<=room:
        return a.copy()
    return dict(a, length=room, finish='length', reward=0, prediction=None)


def load64(path):
    cfg = get(path/'config.json')
    check(cfg['input_sha256']==digest(INPUT) and cfg['context']==65536 and
          cfg['seed']==42 and cfg['samples']==4, 'input configuration')
    old=Results(inputs(cfg),None,path.name)
    for part in sorted(path.glob('attempts-*.jsonl')):
        with part.open('rb') as f:
            consume(f,old)
    return old


def replay(old,end,path,baseline=False):
    path.mkdir(exist_ok=True,parents=True)
    oldmix,oldcontrast,kept,extra,strict,records=[],[],[],[],[],[]
    hist64, hist32 = [0]*5,[0]*5
    c=Counter()
    for i in range(end):
        row=old.rows[i]
        g=[old.parts[i][j] for j in range(4)]
        h=[clip(a) for a in g]
        for a,b in zip(g,h):
            check(correct(a['prediction'],row['answer'])==a['reward'], 'bad original reward')
            check(b['length']+b['prompt_tokens']<=CAP,'budget')
            p=a['prompt_tokens']; n=a['length']; k=b['length']
            c.update(tokens64=n,tokens32=k,cut64=a['finish']=='length',cut32=b['finish']=='length',
                correct64=a['reward'],correct32=b['reward'],attention64=n*(n+1+2*p)//2,
                attention32=k*(k+1+2*p)//2,exact_boundary=n+p==CAP)
        n=sum(a['reward'] for a in g)
        k=sum(a['reward'] for a in h)
        hist64[n]+=1; hist32[k]+=1
        w=sum(a['finish']=='stop' and a['reward']==0 for a in g)
        z=sum(a['finish']=='stop' and a['reward']==0 for a in h)
        if 0<n<4:
            oldmix.append(row)
            if w:
                oldcontrast.append(row)
        if 0<k<4:
            (kept if n<4 else extra).append(row)
            if z:
                strict.append(row)
        records.append(dict(index=i,problem_id=row['id'],prompt_tokens=g[0]['prompt_tokens'],
            correct64=n,correct32=k,wrong_finished64=w,wrong_finished32=z,
            rewards=[a['reward'] for a in h],finish=[a['finish'] for a in h],
            lengths=[a['length'] for a in h],predictions=[a['prediction'] for a in h]))
    if baseline:
        check(oldmix==read(BASE/'selected.jsonl') and oldcontrast==read(BASE/'contrast.jsonl'),
              'baseline pool mismatch')
    mixed=[old.rows[r['index']] for r in records if 0<r['correct32']<4]
    check(len(mixed)==len(kept)+len(extra),'mixed')
    check({x['id'] for x in strict}<={x['id'] for x in oldcontrast}, 'unexpected contrast gain')
    files=dict(retained=kept,added=extra,contrast=strict,selected=mixed,outcomes=records)
    hashes={}
    for name,rows in files.items():
        f=path/(name+'.jsonl')
        atomic(f,jsonl(rows))
        hashes[name]=digest(f)
    summary=dict(utc=stamp(),kind='replay of 64K scores; prompt included',prefix=end,
        old_mixed=len(oldmix),old_contrast=len(oldcontrast),retained=len(kept),newly_mixed=len(extra),
        mixed32=len(mixed),contrast32=len(strict),hist64=hist64,hist32=hist32,**c,sha256=hashes)
    put(path/'summary.json',summary)
    print(path,summary,flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',type=int)
    a=p.parse_args()
    old=load64(PATH)
    end=a.prefix or old.prefix
    cutoff=get(BASE/'DONE.json')['prefix']
    check(cutoff<=end<=old.prefix,'incomplete prefix')
    replay(old,cutoff,ROOT/'original',True)
    replay(old,end,ROOT/f'prefix-{end}')
