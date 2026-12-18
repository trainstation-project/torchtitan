"""Shared-disk protocol. Each job and policy is immutable within a launch."""
import json, time, os, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
G = HERE.parent
ROOT = G.parents[1]
NAME = 'granite41-3b-RL9-math-grpo-mb3-g16-p16-guru30b-02-08-64k-async-tis'
RUN = G/'runs'/NAME
INIT = G/'init/mb3-step4800-fp32'
POOL = G.parent/'math_rl_set_guru_30b_02_08.jsonl'
EVAL = ROOT/'eval_pr/torchtitan-sft/post_train_eval/reasoning'
PY = ROOT/'sft/.venv/bin/python'
CONTEXT = 65536
SIZE = 16
BATCH = 16
ROLES = {'local':4, 'remote':8}
def atomic(path, text):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text)
    tmp.replace(path)
def put(path, value):
    atomic(path,json.dumps(value,allow_nan=False)+'\n')
def get(path):
    import errno
    for i in range(8):
        try: return json.loads(path.read_text())
        except OSError as e:
            if i==7 or e.errno not in (errno.ESTALE,errno.ENOENT): raise
            time.sleep(.25*(i+1))
def stamp():
    return time.strftime('%FT%TZ',time.gmtime())
def log(*args):
    print(stamp(),*args,flush=True)
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def ids():
    return [f'{role}{i}' for role,n in ROLES.items() for i in range(n)]
def policy(v):
    return RUN/'hf'/f'step-{v}'
def path_for(tag):
    import re
    if not re.fullmatch('[a-f0-9]{12}',tag): raise ValueError('bad launch ID')
    return RUN/'launches'/tag
def active():
    key=RUN/'active'
    if key.exists():
        d=path_for(key.read_text().strip())
        if not (d/'END').exists() and (d/'heartbeat').exists() and time.time()-(d/'heartbeat').stat().st_mtime<180:
            return d
    return None

SAVE=4
EVERY=10
TOTAL=1000
def report(step):
    return step>=TOTAL or step%EVERY==0
def roll(step):
    return RUN/'rollouts'/f'step-{step}'
def check_nodes(d):
    if active()!=d: raise RuntimeError('launch no longer active')
    for role in ROLES:
        err=d/(role+'.error')
        if err.exists(): raise RuntimeError(get(err))
        if time.time()-get(d/(role+'.heartbeat'))['time']>120:
            raise RuntimeError('lost heartbeat from '+role)
