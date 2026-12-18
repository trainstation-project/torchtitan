"""Report the current RL10 launch and completed updates without replacing RL9 results."""
import fcntl, re, sys, traceback
from recipe import *
sys.path.insert(0,str(G))
import update_log as old

def running():
    if not (RUN/'driver.lock').exists(): return False
    with (RUN/'driver.lock').open('r') as fp:
        try: fcntl.flock(fp,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError: return True
    return False

def render(live):
    latest=RUN/'state/LATEST'
    saved=int(latest.read_text()) if latest.is_file() else 0
    d=active()
    step=saved
    if d:
        step=get(d/'start.json')['step']
        while (d/f'trained-{step+1}').exists(): step+=1
    lines=[f'- RL10 `{NAME}` completed {step}/{TOTAL} updates. Last recovery point {saved}.']
    if not live:
        lines.append('- Driver stopped. Check launch.log before resuming.')
    elif not d:
        startup=RUN/'startup.json'
        lines.append('- '+(get(startup)['state'] if startup.exists() else 'Checking inputs')+'.')
    else:
        ready=sum((d/(s+'.ready')).is_file() for s in ids())
        try:
            check_nodes(d)
            lines.append(f'- Launch {d.name} has three live supervisors, {ready}/{len(ids())} sampler probes complete.')
        except Exception as e:
            lines.append(f'- Launch {d.name} is waiting for supervisors or reporting a problem. {str(e)[:180]}')
        req=d/'eval-request.json'
        if req.exists():
            from eval_switch import request_dir
            r=get(req)
            phase=request_dir(d,r['step'],r['probe'])
            if not (phase/'resume').exists():
                hosts=sum((phase/(role+'.server')).exists() for role in ROLES)
                done=sum((phase/(role+'.done')).exists() for role in ROLES)
                mode='GPU smoke test' if r['probe'] else 'AIME evaluation'
                lines.append(f'- {mode} at step {r["step"]}. {hosts}/3 servers started, {done}/3 nodes finished.')
            elif not all((phase/(slot+'.restored')).exists() for slot in ids()):
                lines.append('- Restoring the 20 rollout engines.')
        path=d/'progress.json'
        if (d/f'train-{step}.json').is_file():
            lines.append(f'- Update {step+1} dispatched.')
        elif path.is_file() and (p:=get(path))['step']==step:
            lines.append(f"- Update {step+1} has {p['selected']}/{BATCH} groups after {p['consumed']} draws.")
    if (RUN/'STOP').exists(): lines.append('- STOP requested.')
    ev=RUN/'eval'/f'step-{step}'
    if live and report(step) and not (ev/'wandb_metrics.json').exists():
        counts=[]
        for b in ('aime25','aime26'):
            paths=[ev/'shards'/r/b/'samples.jsonl' for r in ROLES] if (ev/'shards').is_dir() else [ev/b/'samples.jsonl']
            count=0
            for p in paths:
                if p.exists():
                    with p.open('rb') as f: count+=sum(row.endswith(b'\n') for row in f)
            counts.append(count)
        lines.append(f'- Step {step} AIME samples saved for 2025 and 2026: {counts[0]}/150 and {counts[1]}/150.')
    summary=['| Update | Draws | Used | Age 1 | Reward | Cut | Finished contrast groups | Loss tokens | Token yield | Entropy | Grad norm | TIS ESS | Seconds |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for i in range(step):
        file=roll(i)/'metrics.json'
        if not file.exists(): continue
        m=get(file)
        if m['rl_step']!=i+1: raise ValueError(file)
        summary.append(f"| {i+1} | {m['rollout/groups_sampled']} | {m['rollout/groups_trained']} | "
            f"{m['rollout/age_one_groups']} | {m['rollout/reward']:.3f} | {m['rollout/share_truncated']:.1%} | "
            f"{m['signal/contrast_groups']} | {m['train/response_tokens']:.0f} | {m['speed/token_yield']:.1%} | "
            f"{m['train/entropy']:.4f} | {m['train/grad_norm']:.3f} | {m['tis/ess_fraction']:.3%} | {m['time/total_s']:.0f} |")
    evtable=old.eval_block(str(RUN)).replace('MB3 step 4800 (start of RL)','Granite 11.1B-token SFT (RL10 start)')
    return {'RL10_STATUS':'\n'.join(lines),'RL10_EVAL':evtable,'RL10_STEPS':'\n'.join(summary)}

def refresh(live):
    blocks=render(live)
    print(stamp(),blocks['RL10_STATUS'],flush=True)
    path=ROOT/'RL_EXPERIMENT_LOG.md'
    with (ROOT/'RL_EXPERIMENT_LOG.md.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        orig=new=path.read_text()
        for k,body in blocks.items(): new=old.replace_block(new,k,body)
        if orig!=new:
            new=re.sub('^Last updated: .*','Last updated: '+old.utc(),new,count=1,flags=re.M)
            atomic(path,new)

if __name__=='__main__':
    with (RUN/'progress.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            live=running()
            try: refresh(live)
            except Exception:
                if '--watch' not in sys.argv: raise
                traceback.print_exc()
            if not live or '--watch' not in sys.argv: break
            time.sleep(120)
