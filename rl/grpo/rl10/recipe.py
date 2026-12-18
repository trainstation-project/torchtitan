"""RL10 training only. The concurrent 64K screening job still uses common.py."""
from common import (ROOT, HERE, G, PY, EVAL, MODEL, REV, SOURCE, atomic, put, get, stamp,
                    log, digest, os, time, json, Path)

NAME = 'granite41-3b-RL10-math-grpo-mix11b-olmo7992-g8-p64-32k-3node-async-tis'
RUN = G/'runs'/NAME
INIT = RUN/'hf/step-0'
POOL = RUN/'train.jsonl'
CANDIDATE = G.parent/'analysis/public_rl_20261217/olmo_nemotron/single_integer/olmo_13147/checked_keep.jsonl'
POOL_SHA = 'ae721703151629b2ed33079c2859318be25c5b374aef966a5828499bd6da5a18'
POOL_SIZE = 7992
CONTEXT = 32768
SIZE = 8
BATCH = 64
MAX_DRAWS = 15 * BATCH
ROLES = {'local': 4, 'remote': 8, 'extra': 8}
TRAIN_GPUS = (4, 5, 6, 7)
TRAIN_DEVICES = ','.join(map(str, TRAIN_GPUS))
LR = 1e-6
TIS_CAP = 2.
MAX_AGE = 1
EVAL_CONTEXT = 131072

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

# Full recovery points and reference AIME evaluations, in completed updates.
SAVE=10
EVERY=10
TOTAL=1000
def report(step):
    return step>=TOTAL or step%EVERY==0
def roll(step):
    return RUN/'rollouts'/f'step-{step}'

def configuration():
    return dict(pool=str(POOL), size=POOL_SIZE, pool_sha256=POOL_SHA, model=MODEL, revision=REV,
        init=str(INIT), step0_sha256=get(RUN/'model.json')['step0_sha256'],
        dispatcher='round_robin', consumption='fifo', ahead_prompts=2*len(ids()), max_draws=MAX_DRAWS,
        context=CONTEXT, group_size=SIZE, prompts=BATCH, max_age=MAX_AGE, tis_cap=TIS_CAP,
        lr=LR, optimizer='AdamW', betas=[.9,.98], weight_decay=.1, reduction='global_token_mean',
        std_normalization=True, overlong='baseline', length_penalty=0, seed=0,
        eval_every=EVERY, save_every=SAVE, steps=TOTAL, eval_context=EVAL_CONTEXT,
        trainer_gpus=len(TRAIN_GPUS), rollout_gpus=len(ids()), nodes=len(ROLES), roles=ROLES,
        fa_library='flash2', temperature=1., top_p=1.)

def verify_prepared():
    plan=configuration()
    if get(RUN/'prepared.json')!=plan:
        raise ValueError('staged RL10 configuration mismatch')
    if (RUN/'config.json').exists() and get(RUN/'config.json')!=plan:
        raise ValueError('different configuration on resume')
    return plan

def validate_hosts(hosts):
    if (hosts.keys()!=ROLES.keys() or not all(hosts.values()) or
            len(set(hosts.values()))!=len(ROLES)):
        raise ValueError('RL10 requires a distinct host per role')

def check_nodes(d):
    if active()!=d: raise RuntimeError('launch no longer active')
    hosts=get(d/'start.json')['hosts']
    validate_hosts(hosts)
    for role,n in ROLES.items():
        err=d/(role+'.error')
        if err.exists(): raise RuntimeError(get(err))
        beat=get(d/(role+'.heartbeat'))
        if (beat['host']!=hosts[role] or len(set(beat['pids']))!=n or
                not -15 <= time.time()-beat['time'] <= 120):
            raise RuntimeError('invalid or expired heartbeat from '+role)
