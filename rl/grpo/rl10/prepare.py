"""Local CPU staging only. Installing a final training pool is a separate action."""
import argparse, json, hashlib
from recipe import *
from model_assets import FILES
from checkpoint import export
from safetensors.torch import load_file
from safetensors import safe_open
import torch

def stage():
    if active() or (RUN/'state/LATEST').exists() or (RUN/'config.json').exists():
        raise RuntimeError('run already initialized')
    for sub in ('state','rollouts','logs','hf','eval','launches'):
        (RUN/sub).mkdir(parents=True,exist_ok=True)
    meta=get(SOURCE/'verified.json')
    if (meta['id'],meta['revision'])!=(MODEL,REV): raise RuntimeError('unverified source')
    index=get(SOURCE/'model.safetensors.index.json')['weight_map']
    state={}
    for name in FILES:
        src=SOURCE/name
        row=meta['files'][name]
        if 'lfs' in row:
            if digest(src)!=row['lfs']['oid']: raise ValueError(name)
        elif hashlib.sha1(f"blob {row['size']}\0".encode()+src.read_bytes()).hexdigest()!=row['oid']:
            raise ValueError(name)
        if name.endswith('.safetensors'):
            values=load_file(str(src),device='cpu')
            if set(values)!={k for k,v in index.items() if v==name}: raise ValueError(name)
            state.update(values)
    if 'model.embed_tokens.weight' not in state or set(index)!=set(state):raise ValueError('bad index')
    if not policy(0).exists():
        export(state,policy(0),SOURCE,torch.bfloat16)
    with safe_open(policy(0)/'model.safetensors',framework='pt',device='cpu') as sf:
        assert set(state)==set(sf.keys())
        for k,t in state.items():
            assert t.dtype==torch.bfloat16 and torch.equal(t,sf.get_tensor(k)), k
    for name in FILES:
        if not name.startswith('model') and name!='config.json':
            assert (policy(0)/name).read_bytes()==(SOURCE/name).read_bytes(),name
    assert get(policy(0)/'config.json')==get(SOURCE/'config.json')
    info=dict(model=MODEL,revision=REV,tensors=len(state),parameters=sum(t.numel() for t in state.values()),
              step0_sha256=digest(policy(0)/'model.safetensors'),source=str(SOURCE))
    put(RUN/'model.json',info)
    print(info,flush=True)

def install_pool(path):
    if active() or (RUN/'state/LATEST').exists() or (RUN/'config.json').exists():
        raise RuntimeError('run already initialized')
    import re
    body=path.read_bytes()
    if hashlib.sha256(body).hexdigest()!=POOL_SHA:
        raise ValueError('expected the reviewed OLMo pool, unchanged')
    rows=[json.loads(line) for line in body.splitlines()]
    if len(rows)!=POOL_SIZE or len({r['id'] for r in rows})!=POOL_SIZE:
        raise ValueError('incorrect count or duplicate question ID')
    if len({r['question'] for r in rows})!=POOL_SIZE:
        raise ValueError('duplicate question')
    for r in rows:
        if (not re.fullmatch(r'olmo_math_[0-9]{5}',r['id']) or
                not re.fullmatch(r'0|-?[1-9][0-9]*',r['answer']) or
                not r['question'].strip() or r'\boxed' in r['question']):
            raise ValueError(r['id'])
    if POOL.exists() and POOL.read_bytes()!=body:
        raise RuntimeError('training pool already pinned')
    if not POOL.exists(): atomic(POOL,body.decode('utf8'))
    if digest(POOL)!=POOL_SHA: raise ValueError('copy failed')
    put(RUN/'pool.json',dict(model=MODEL,revision=REV,sha256=POOL_SHA,size=POOL_SIZE,
                             source=str(path.resolve())))
    from packets import pool
    pool.cache_clear()
    pool()
    put(RUN/'prepared.json',configuration())
    print('Prepared, launch not requested',verify_prepared(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pool',type=Path,default=CANDIDATE)
    args=p.parse_args()
    stage()
    install_pool(args.pool)
