"""Trainer for RL10. A commit references 64 mixed-reward prompt groups in draw order."""
import gc, checkpoint
from learning import *
from packets import train_rows, pool

def check_behavior(d,model,dev,step):
    info=[]
    for slot in ids()[dev.index::dist.get_world_size()]:
        a=get(d/(slot+'.ready'))
        if a['version']!=step: raise ValueError('wrong initial version')
        info.append(dict(seq=a['prompt']+a['ids'],n_prompt=len(a['prompt'])))
    pred=T.old_logprobs(model,[[i] for i in range(len(info))],info,ARGS,dev)
    for i,slot in enumerate(ids()[dev.index::dist.get_world_size()]):
        actual=torch.tensor(get(d/(slot+'.ready'))['lp'])
        diff=float((pred[i]-actual).abs().mean())
        log('behavior check',slot,diff)
        if not math.isfinite(diff) or diff>.15: raise RuntimeError('logprob alignment failed')

def train(d,start):
    pool()
    src=INIT if start==0 else RUN/'state'/f'step-{start}'
    model,opt,dev=setup(src)
    if dev.index==0: log('trainable policy',src)
    check_behavior(d,model,dev,start)
    dist.barrier()
    if dev.index==0: put(d/f'trainer-{start}.ready',dict(step=start))
    saved=start
    for k in range(start,TOTAL):
        batch=d/f'train-{k}.json'
        while not batch.exists():
            if (d/'finish').exists() or active()!=d:
                if dev.index==0 and k>saved:
                    checkpoint.save_state(model,opt,str(RUN),k,str(INIT),2)
                dist.barrier()
                return
            time.sleep(2)
        groups=get(batch)
        if len(groups)!=BATCH or len({s['draw'] for s in groups})!=BATCH: raise ValueError('batch size')
        samples=[r for i,s in enumerate(groups) for r in train_rows(d/f"{s['draw']}.npz",s,k,i)]
        if dev.index==0: log('training',k+1,len(samples),'finished samples')
        m=update(model,opt,dev,samples,k)
        del samples
        step=k+1
        if dev.index==0:
            log('update',step,m)
            checkpoint.write_hf(model,str(policy(step)),str(INIT),torch.bfloat16)
            if step%SAVE==0 or report(step):
                checkpoint.save_state(model,opt,str(RUN),step,str(INIT),2)
                saved=step
            put(roll(k)/'train_metrics.json',dict(metrics=m))
            put(d/f'trained-{step}',dict(step=step,metrics=m))
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        if report(step): break

if __name__=='__main__':
    train(path_for(sys.argv[1]),int(sys.argv[2]))
    dist.destroy_process_group()
