from recipe import *
import random
import numpy as np
from functools import lru_cache

@lru_cache
def pool():
    info=get(RUN/'pool.json')
    if (info['sha256']!=POOL_SHA or info['size']!=POOL_SIZE or digest(POOL)!=POOL_SHA or
            info['model']!=MODEL or info['revision']!=REV):
        raise ValueError('RL10 pool provenance changed')
    with POOL.open() as fp:
        rows=list(map(json.loads,fp))
    if len(rows)!=info['size'] or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('bad pool size or duplicate IDs')
    return rows

@lru_cache(maxsize=3)
def order(epoch):
    order=list(range(len(pool())))
    random.Random(epoch).shuffle(order)
    return order

def problem(draw):
    epoch,k=divmod(draw,len(pool()))
    return pool()[order(epoch)[k]]

def pack(path,draw,version,prompt,answers):
    ids,lp,finish,rewards=zip(*answers)
    lengths=list(map(len,ids))
    summary=dict(draw=draw,problem_id=problem(draw)['id'],version=version,
                 lengths=lengths,finish=list(finish),rewards=list(rewards),epoch=draw//len(pool()))
    if len(answers)!=SIZE or not all(i.shape==p.shape and i.ndim==1 and i.size for i,p in zip(ids,lp)):
        raise ValueError('bad group')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,ids=np.concatenate(ids),lp=np.concatenate(lp),
                 prompt=np.asarray(prompt,dtype=np.int32),summary=json.dumps(summary))
    tmp.replace(path)
    return summary

def valid(g):
    return len(g['rewards'])==SIZE and 0<sum(g['rewards'])<SIZE

def unpack(path,summary,step):
    with np.load(path,allow_pickle=False) as data:
        s=json.loads(str(data['summary']))
        if s!=summary or not valid(s) or not 0<=step-s['version']<=MAX_AGE:
            raise ValueError('invalid group, stale policy or mismatched packet')
        if s['problem_id']!=problem(s['draw'])['id']: raise ValueError('problem mismatch')
        ids,lp,p=data['ids'],data['lp'],data['prompt']
    if ids.ndim!=1 or ids.shape!=lp.shape or not np.isfinite(lp).all() or (lp>1e-4).any():
        raise ValueError('invalid token logprobs')
    if not len(p) or min(ids.min(),p.min())<0 or max(ids.max(),p.max())>=100352:
        raise ValueError('invalid token IDs')
    off=0
    for n,r,f in zip(s['lengths'],s['rewards'],s['finish'],strict=True):
        if n<=0 or n+len(p)>CONTEXT or r not in (0,1):
            raise ValueError('bad length or reward')
        if f=='stop':
            if ids[off+n-1]!=100257: raise ValueError('bad EOS')
        elif f!='length' or n+len(p)!=CONTEXT or r!=0: raise ValueError('invalid truncation')
        off+=n
    if off!=len(ids): raise ValueError('bad offsets')
    return ids,lp,p

def train_rows(path,summary,step,gi):
    import torch
    from trainer import group_advantages
    ids,lp,p=unpack(path,summary,step)
    off=0
    advantages=group_advantages(summary['rewards'])
    for n,adv,f in zip(summary['lengths'],advantages,summary['finish'],strict=True):
        if f=='stop':
            yield dict(group=gi,seq=np.concatenate((p,ids[off:off+n])),n_prompt=len(p),
                       behavior=torch.from_numpy(lp[off:off+n].copy()),adv=adv)
        off+=n
