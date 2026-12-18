"""Shared I/O and the original 64K screening settings. Training uses recipe.py."""
import json, time, os, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
G = HERE.parent
ROOT = G.parents[1]
from model_assets import MODEL, REV, SOURCE
NAME = 'granite41-3b-RL10-math-grpo-mix11b-g16-p16-64k-async-tis'
RUN = G/'runs'/NAME
INIT = RUN/'hf/step-0'
POOL = RUN/'train.jsonl'
EVAL = ROOT/'eval_pr/torchtitan-sft/post_train_eval/reasoning'
PY = ROOT/'sft/.venv/bin/python'
CONTEXT = 65536
SIZE = 16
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

def policy(v):
    return RUN/'hf'/f'step-{v}'
