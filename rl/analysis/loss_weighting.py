"""CPU-only review of GRPO loss coefficients. No model, gradients or counterfactual reward."""
from pathlib import Path
import json
import numpy as np
from token_yield import SCREEN, R9, read, verify

def history():
    for step in range(120):
        d=R9/'rollouts'/f'step-{step}'
        draws=json.loads((d/'batch.json').read_text())['draws']
        rows=[r for r in read(d/'groups_all.jsonl') if r['draw'] in draws]
        m=json.loads((d/'metrics.json').read_text())
        assert len(rows)==16 and m['check/first_update_max_abs_log_ratio']==0
        assert [r['draw'] for r in rows]==draws
        yield rows,m

def contrast():
    manifest=json.loads((SCREEN/'contrast_summary.json').read_text())
    done=json.loads((SCREEN/'DONE.json').read_text())
    verify(SCREEN/'contrast.jsonl',manifest['sha256'])
    verify(SCREEN/'outcomes.jsonl',done['outcomes_sha256'])
    rows=sorted(read(SCREEN/'outcomes.jsonl'),key=lambda r:r['index'])[:done['prefix']]
    rows=[r for r in rows if 0<sum(r['rewards'])<r['finish'].count('stop')]
    assert len(rows)==1301
    assert [r['problem_id'] for r in rows]==[r['id'] for r in read(SCREEN/'contrast.jsonl')]
    return rows

def share(w,mask):
    return 100*w[mask].sum()/w.sum()

def summarize(rows,m=None):
    f=np.asarray([r['finish'] for r in rows])
    r=np.array([x['rewards'] for x in rows])
    length=np.array([x['lengths'] for x in rows])
    keep=f=='stop'
    assert np.all(r[~keep]==0) and np.all((r.sum(axis=1)>0)&(r.sum(axis=1)<r.shape[1]))
    assert np.all(keep|(f=='length')) and np.all(length>0)
    adv=(r-r.mean(1,keepdims=True))/(r.std(1,keepdims=True)+1e-6)
    n=length[keep]
    a=adv[keep]
    aid=np.nonzero(keep)[0]
    pos=a>0
    short=n<=4096
    long=n>32768
    clean=keep.all(axis=1)
    both=(keep&(r==0)).any(1)
    meanpos=(length*r).sum(1)/r.sum(1)
    meanneg=(length*(keep&(r==0))).sum(1)/np.maximum(1,(keep&(r==0)).sum(1))
    ratio=meanneg[clean]/meanpos[clean]
    out=dict(prompts=len(rows),responses=len(n),tokens=int(n.sum()),positive_only=int((~both).sum()),
             clean_prompts=int(clean.sum()),avg_tokens=n.mean(),
             pctl=np.percentile(n,[0,1,10,50,90,99,100]).tolist(),
             mean_pos=n[pos].mean(),mean_neg=n[~pos].mean(),
             clean_median_neg_pos_ratio=float(np.median(ratio)) if len(ratio) else None,
             clean_neg_longer_count=int((ratio>1).sum()),clean_neg_twice_count=int((ratio>2).sum()),
             clean_pos_twice_count=int((ratio<.5).sum()),
             clean_pos_rate=float((meanpos[clean]/(meanpos[clean]+meanneg[clean])).mean()) if len(ratio) else None)
    if m:
        assert len(n)==m['train/rollouts'] and n.sum()==m['train/response_tokens']
        out.update(tis_ess=m['tis/ess_fraction'],loss_err_abs=abs(-(a@n)/n.sum()-m['train/loss']),
                   observed_grad_norm=m['train/grad_norm'])
    for method,coef in [('count',np.ones_like(a)),('token',np.abs(a)*n),('seq',np.abs(a))]:
        g=np.bincount(aid,weights=coef,minlength=len(rows))
        gp=np.bincount(aid,weights=coef*pos,minlength=len(rows))
        # Per-token coefficient squared then summed over tokens of a sequence.
        # A sensitivity diagnostic, not the squared norm of the true update.
        sq=coef**2/n
        vals=dict(short=share(coef,short),tiny=share(coef,n<=1024),long=share(coef,long),
                  very_long=share(coef,n>49152),pos=share(coef,pos),pos_only=share(coef,~both[aid]),
                  pos_long=share(coef[pos],long[pos]),neg_long=share(coef[~pos],long[~pos]),
                  pos_short=share(coef[pos],short[pos]),neg_short=share(coef[~pos],short[~pos]),
                  eff_prompts=g.sum()**2/(g@g),top25=100*np.sort(g)[-round(len(rows)/4):].sum()/g.sum(),
                  max_prompt=100*g.max()/g.sum(),sq_share_short=share(sq,short),sq_share_tiny=share(sq,n<=1024),
                  clean_pos=share(coef[clean[aid]],pos[clean[aid]]) if clean.any() else None,
                  unbalanced_clean=int(((abs(gp/g-.5)>.1666667)&clean).sum()))
        out[method]=vals
        if method=='seq':assert np.allclose((gp/g)[clean],.5)
    return out

def hist_report(hist):
    steps=[summarize(rows,m) for rows,m in hist]
    out=summarize([r for rows,m in hist for r in rows])
    out['mean_step']={k:np.mean([s[k] for s in steps]) for k in ('tis_ess','observed_grad_norm','loss_err_abs')}
    for mode in ('seq','token','count'):
        out['mean_step'][mode]={k:np.mean([s[mode][k] for s in steps if s[mode][k] is not None])
                               for k in steps[0][mode] if k!='unbalanced_clean'}
    return out

if __name__=='__main__':
    hist=list(history())
    new=contrast()
    out={'new_g4':summarize(new),'rl9_120':hist_report(hist),'rl9_91_120':hist_report(hist[-30:])}
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))

