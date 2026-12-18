"""Single GRPO update per batch with detached behavior correction."""
from recipe import *
import sys, types, math
import numpy as np
import torch
import torch.distributed as dist
sys.path.insert(0,str(G))
import trainer as T
ARGS=types.SimpleNamespace(fa_library='flash2',no_grad_checkpoint=False,max_len=CONTEXT,
    token_budget=CONTEXT,nograd_token_budget=CONTEXT,pad_id=100257,head_chunk=4096)
CAP=TIS_CAP
def weight(old,beh):
    # pi_before_update / pi_behavior, separate from PPO's pi_live / pi_before_update.
    if old.shape!=beh.shape or not torch.isfinite(beh).all() or not torch.isfinite(old).all():
        raise ValueError('behavior token probabilities missing or nonfinite')
    return (old.detach().float()-beh.detach().float()).clamp(max=math.log(CAP)).exp()

def gradients(model,samples,batch,old,dev):
    h,targets,counts=T.hidden_of_response_tokens(model,batch,samples,ARGS.pad_id,dev)
    leaf=h.detach().float().requires_grad_(True)
    ref=torch.cat([old[i] for i in batch])
    beh=torch.cat([samples[i]['behavior'] for i in batch])
    w=weight(ref,beh).to(dev)
    adv=torch.cat([torch.full((n,),samples[i]['adv'],dtype=torch.float32)
                   for i,n in zip(batch,counts)]).to(dev)
    stats=torch.zeros(9,dtype=torch.float64,device=dev)
    stats[3:8]=torch.stack([w.sum(),w.square().sum(),(w>=CAP).sum(),
        (ref-beh).abs().sum().to(dev),w.new_tensor(len(w))])
    ref=ref.to(dev)
    for a in range(0,len(leaf),ARGS.head_chunk):
        sl=slice(a,a+ARGS.head_chunk)
        lp,ent=T.head_logprobs(model,leaf[sl],targets[sl],want_entropy=True)
        loss,_,_,_=T.clipped_surrogate(lp,ref[sl],adv[sl],.2,.28,10.)
        total=(loss*w[sl]).sum()
        total.backward()
        with torch.no_grad():
            stats[:3]+=torch.stack([total,ent.sum(),lp.sum()])
            stats[8]=torch.maximum(stats[8],(lp-ref[sl]).abs().max())
        del total,lp,ent,loss
    h.backward(leaf.grad.to(h.dtype))
    return stats

def setup(src):
    rank=int(os.getenv('LOCAL_RANK',0))
    torch.cuda.set_device(rank)
    dev=torch.device('cuda',rank)
    if int(os.getenv('WORLD_SIZE',1))>1: dist.init_process_group('nccl')
    model=T.policy_from_pretrained(str(src),ARGS,dev).to(dev)
    if not model.config.tie_word_embeddings or model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Granite input/output weights must remain tied')
    model.train()
    model.config.use_cache=False
    model.gradient_checkpointing_enable()
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim>=2],weight_decay=.1),
                          dict(params=[p for p in model.parameters() if p.ndim<2],weight_decay=0.)],
                          lr=LR,betas=(.9,.98),fused=True)
    if src!=INIT:
        opt.load_state_dict(torch.load(src/'optimizer.pt',map_location=dev,weights_only=True))
    T.allocate_optimizer_state(opt,list(model.parameters()))
    return model,opt,dev

def update(model,opt,dev,samples,step,smoke=False):
    world=dist.get_world_size() if dist.is_initialized() else 1
    plan=T.plan_minibatches(samples,BATCH,world,step)
    if len(plan)!=1: raise ValueError('require exactly one optimizer step')
    batches=T.microbatches(plan[0][dev.index],samples,CONTEXT)
    opt.zero_grad(set_to_none=True)
    t=time.monotonic()
    old=T.old_logprobs(model,batches,samples,ARGS,dev)
    t1=time.monotonic()
    if smoke:
        for i,x in old.items():
            if 'behavior' not in samples[i]: samples[i]['behavior']=x+0.01
    stats=torch.zeros(9,dtype=torch.float64,device=dev)
    for batch in batches:
        T.add_stats(stats,gradients(model,samples,batch,old,dev))
    if world>1:
        maximum=stats[-1:].clone()
        dist.all_reduce(stats)
        dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
        stats[-1]=maximum[0]
    loss,entropy,lp,sw,sw2,capped,diff,n,peak=stats.tolist()
    if peak!=0 or not torch.isfinite(stats).all() or n!=sum(len(s['seq'])-s['n_prompt'] for s in samples) or n==0:
        raise ValueError(('trainer forward mismatch',stats.tolist()))
    if diff/n>.5 or sw/n<.5 or sw/n>1.5:
        raise ValueError(('excessive behavior mismatch',diff/n,sw/n))
    for p in model.parameters():
        if p.grad is None: p.grad=torch.zeros_like(p)
        if world>1: dist.all_reduce(p.grad)
        p.grad.div_(n)
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    if norm==0: raise ValueError('zero gradient')
    lr=opt.param_groups[0]['lr']
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {'train/lr':lr,'train/grad_clipped':int(norm>1.),'train/loss':loss/n,'train/entropy':entropy/n,'train/logprob_mean':lp/n,
            'train/response_tokens':n,'train/grad_norm':norm,'train/rollouts':len(samples),
            'train/groups':len({s['group'] for s in samples}),'check/first_update_max_abs_log_ratio':peak,
            'tis/mean':sw/n,'tis/ess_fraction':sw**2/(sw2*n),'tis/capped_fraction':capped/n,
            'tis/abs_logdiff':diff/n,'time/old_logprobs_s':t1-t,'time/updates_s':time.monotonic()-t1,
            'mem/peak_gib':torch.cuda.max_memory_allocated()/2**30}

if __name__=='__main__':
    model,opt,dev=setup(INIT)
    log('smoke model loaded',dev)
    torch.manual_seed(71)
    samples=[dict(group=i,seq=torch.randint(10,30000,(n,)).tolist(),adv=(-1.)**i,n_prompt=20)
             for i,n in enumerate([CONTEXT,8192,4096,2048])]
    stats=update(model,opt,dev,samples,0,True)
    log('smoke',stats)
    if dev.index==0 and (HERE/'probe.json').is_file():
        d=get(HERE/'probe.json')
        # Compare to the initial policy on a fresh process separately.
        log('probe tokens',len(d['ids']))
    if dist.is_initialized(): dist.destroy_process_group()
