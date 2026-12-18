"""Refresh RL9 progress without changing the historical RL8 tables."""
from common import *
import sys,fcntl,re,traceback
sys.path.insert(0,str(G))
import update_log as old

def render(d):
    latest=RUN/'state/LATEST'
    saved=int(latest.read_text()) if latest.is_file() else 0
    initial=get(d/'start.json')['step']
    n=initial
    while (d/f'trained-{n+1}').exists(): n+=1
    records=[]
    for k in range(n):
        r=roll(k)
        if (r/'metrics.json').is_file(): records.append((k+1,get(r/'metrics.json')))
    live=active()==d
    health='controller heartbeat absent or launch ended'
    if live:
        try:
            check_nodes(d)
            health='both supervisors reporting'
        except Exception as e: health='check workers ('+str(e)+')'
    if (RUN/'STOP').exists(): health+=' / STOP requested'
    status=[f'- RL9 `{NAME}` launched {d.name}, {health}.',
            f'- Completed updates {n}/{TOTAL}. Last recoverable step {saved} (0 means original MB3).',
            f'- {get(d/"start.json")["host"]} hosts the trainer and 4 samplers. {get(d/"start.json")["remote"]} hosts 8 samplers.']
    if live:
        p=d/'progress.json'
        if (d/f'train-{n}.json').exists(): status.append(f'- Update {n+1} dispatched to the trainer.')
        elif p.exists() and (x:=get(p))['step']==n:
            status.append(f"- Collecting update {n+1}. Selected {x['selected']}/16 groups after consuming {x['consumed']} draws.")
        else: status.append(f'- Dispatched {len(list(d.glob("*.job")))} sampling jobs since launch. Returned {len(list(d.glob("*.result")))} so far.')
    a=['| Update | Draws | Mixed | Used | Age 1 | Expired | Mean reward | Cut | Mean tokens |','|---|---|---|---|---|---|---|---|---|']
    b=['| Update | Loss | Grad norm | Tokens | Mean TIS | ESS fraction | TIS capped | Mean abs log difference | Elapsed s |','|---|---|---|---|---|---|---|---|---|']
    for step,m in records:
        a.append(f"| {step} | {m['rollout/groups_sampled']} | {m['rollout/groups_informative']} | {m['rollout/groups_trained']} | {m['rollout/age_one_groups']} | {m['rollout/expired']} | {m['rollout/reward']:.3f} | {m['rollout/share_truncated']:.1%} | {m['rollout/response_tokens_mean']:.0f} |")
        b.append(f"| {step} | {m['train/loss']:.4f} | {m['train/grad_norm']:.3f} | {m['train/response_tokens']:.0f} | {m['tis/mean']:.4f} | {m['tis/ess_fraction']:.4f} | {m['tis/capped_fraction']:.5%} | {m['tis/abs_logdiff']:.4f} | {m['time/total_s']:.0f} |")
    return dict(STATUS='\n'.join(status),EVAL=old.eval_block(str(RUN)),ROLLOUTS='\n'.join(a),TRAINING='\n'.join(b))

def refresh(d):
    blocks=render(d)
    path=ROOT/'RL_EXPERIMENT_LOG.md'
    with (ROOT/'RL_EXPERIMENT_LOG.md.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        original=path.read_text()
        if '## 8. RL9' not in original: raise RuntimeError('missing RL9 headings')
        if (RUN/'active').read_text().strip()!=d.name: return
        s=original
        for key,val in blocks.items():
            s=old.replace_block(s,key,val)
        if s!=original:
            s=re.sub('^Last updated: .*','Last updated: '+old.utc(),s,count=1,flags=re.M)
            atomic(path,s)
    print(stamp(),blocks['STATUS'],flush=True)

if __name__=='__main__':
    d=path_for((RUN/'active').read_text().strip())
    if '--watch' not in sys.argv: refresh(d)
    else:
        with (RUN/'progress.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    refresh(d)
                    if active()!=d: break
                except Exception: traceback.print_exc()
                time.sleep(120)
