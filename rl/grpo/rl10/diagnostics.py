"""Numeric metrics only. Draws, selected groups and unmasked loss tokens have different denominators."""
from statistics import mean,pstdev
import math

def pct(values,p):
    x=sorted(values)
    return x[math.ceil(len(x)*p)-1]

def enrich(m,k,seen,batch,jobs):
    lengths=[]; good=[]; bad=[]; lost=0; mixed=0; cut_only=0
    for g in seen:
        correct=sum(g['rewards'])
        if 0<correct<len(g['rewards']):
            mixed+=1
            lost+=k-g['version']>1
        cut_only+=all(x=='length' for x in g['finish'])
        for t,r,f in zip(g['lengths'],g['rewards'],g['finish'],strict=True):
            lengths.append(t)
            if f=='stop':(good if r else bad).append(t)
    tokens=positive=contrast=0
    adv=[]
    for g in batch:
        r=g['rewards'];mu=mean(r);sd=pstdev(r)+1e-6
        contrast+=any(f=='stop' and not a for f,a in zip(g['finish'],r))
        for n,a,f in zip(g['lengths'],r,g['finish'],strict=True):
            if f=='stop':
                tokens+=n;positive+=n*a;adv.append((a-mu)/sd)
    if not tokens or tokens!=m['train/response_tokens']:
        raise ValueError('rollout masks disagree with trainer')
    step_s=m['time/total_s']
    m.update({
        'length/p50':pct(lengths,.50),'length/p90':pct(lengths,.90),'length/p99':pct(lengths,.99),
        'length/over_32k':sum(n>32768 for n in lengths)/len(lengths),
        'signal/all_cut_groups':cut_only,'signal/contrast_groups':contrast,
        'signal/positive_only_groups':len(batch)-contrast, 'signal/positive_token_share':positive/tokens,
        'signal/adv_mean':mean(adv),'signal/adv_std':pstdev(adv),
        'async/age_mean':mean(k-g['version'] for g in batch),'async/expired_mixed_groups':lost,
        'async/expired_mixed_fraction':lost/mixed,'async/selected_fraction':len(batch)/len(seen),
        'async/min_worker_jobs':min(jobs.values()),'async/max_worker_jobs':max(jobs.values()),
        'speed/consumed_tokens_s':sum(lengths)/step_s,'speed/update_tokens_s':tokens/m['time/updates_s'],
        'speed/token_yield':tokens/sum(lengths),'speed/wait_fraction':m['rollout/seconds']/step_s,
        'tis/weight_std':m['tis/mean']*math.sqrt(max(0.,1/m['tis/ess_fraction']-1)),
        'policy/before':k,'policy/after':k+1,
    })
    if good:m['length/correct_mean']=mean(good)
    if bad:m['length/wrong_mean']=mean(bad)
    for slot,n in jobs.items(): m['dispatch/'+slot]=n
    return m
