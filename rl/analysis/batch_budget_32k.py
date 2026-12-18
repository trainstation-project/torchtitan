"""Estimate per-update sampling needs from 4 draws per prompt, without policy drift or stale rollouts.

Use the 32K complete-positive + complete-negative screen for all comparisons.
Run with OPENBLAS_NUM_THREADS=1 python -B batch_budget_32k.py in rl/analysis.
"""
import json
from itertools import combinations
from math import comb, factorial, prod
import numpy as np
from context_replay import load_answers, split_review

def categories(groups):
    # 32K right, 32K finished wrong, late right, late finished wrong, 64K cut.
    counts = np.zeros((len(groups), 5), dtype=int)
    weights = np.zeros((2, len(groups), 5), dtype=float)
    for i, group in enumerate(groups):
        for a in group:
            n = a['length']
            cap = 32768 - a['prompt_tokens']
            j = 4 if a['finish']=='length' else (2*int(n > cap) + 1-a['reward'])
            counts[i,j] += 1
            weights[0,i,j] += min(n, cap)
            weights[1,i,j] += n
    assert np.all(counts.sum(axis=1)==len(groups[0]))
    return counts, weights

def simplex(n):
    return np.array([np.diff((-1, *cuts, n+4))-1 for cuts in combinations(range(n+4), 4)])

def em(hist, bins, p, prior, rounds):
    # Fit a mixture of multinomials from frequency moments, optionally weighted by tokens.
    d = bins[0].sum()
    mat = np.ones((len(bins), len(p)))
    for j in range(5):
        mat *= p[None,:,j] ** bins[:,j,None]
    mat *= np.array([factorial(d)/prod(factorial(x) for x in k) for k in bins])[:,None]
    assert np.allclose(mat.sum(axis=0), 1)
    hist = np.atleast_2d(hist)
    scale = hist.sum(axis=1,keepdims=True)
    frac = hist / scale
    mass = np.tile(prior / prior.sum(), (len(hist),1))
    for _ in range(rounds):
        mass *= (frac / np.maximum(mass @ mat.T, 1e-20)) @ mat
    assert np.allclose(mass.sum(axis=1),1)
    return mass * scale

def fit(c, w, resolution, power, rounds, known_hist=None):
    # Grid of possible prompt-level probabilities. Vary initialization to expose extrapolation risk.
    p = simplex(resolution) / resolution
    prior = np.prod(p+0.5/resolution,axis=1)**power
    bins4, bins3 = simplex(4),simplex(3)
    ix = {tuple(row):i for i,row in enumerate(bins4)}
    hist = known_hist if known_hist is not None else np.bincount([ix[tuple(row)] for row in c], minlength=len(ix))
    prompts = em(hist,bins4,p,prior,rounds)[0]
    # A generated token on a focal answer sees three other answers for the same prompt.
    # Each row estimates token mass of a given type, as in token_yield.py.
    bytype = np.zeros((2,5,len(bins3)))
    for j in range(5):
        for h,k in enumerate(bins3):
            target = k.copy()
            target[j] += 1
            bytype[:,j,h] = w[:,np.all(c==target,axis=1),j].sum(axis=1)
    assert np.allclose(bytype.sum(axis=2),w.sum(axis=1))
    tok = em(bytype.reshape(10,-1),bins3,p,prior,rounds).reshape(2,5,-1)
    results = {}
    a,b,r,s,t = p.T
    for screen in (2,4):
        event = np.clip(1-(1-a)**screen-(1-b)**screen+(1-a-b)**screen,0,1)
        mass = prompts*event
        avg = lambda values: float((mass @ values)/mass.sum())
        for cap_idx,(cap,y,n,cut) in enumerate(((32,a,b,r+s+t),(64,a+r,b+s,t))):
            selected = tok[cap_idx]*event
            pos = selected[0] + (selected[2] if cap==64 else 0)
            neg = selected[1] + (selected[3] if cap==64 else 0)
            mean = selected.sum()/(4*mass.sum())
            for g in ((2,) if screen==2 else ((8,12) if known_hist is not None else (8,16))):
                mixed = avg(1-y**g-(1-y)**g)
                contrast = avg(1-(1-y)**g-(1-n)**g+cut**g)
                assert 0 < contrast <= mixed <= 1
                active = (pos @ (1-y**(g-1)) + neg @ (1-(1-y)**(g-1))) / selected.sum()
                # Historical G12 uses a 512-response equivalent for comparing costs.
                batch = 512/g
                generated = mean*512/mixed
                results[f's{screen}_{cap}k_g{g}'] = {
                    'screen_probability':mass.sum()/hist.sum(), 'mean_reply_tokens':mean,
                    'p_correct':avg(y), 'cut_fraction':avg(cut), 'p_mixed':mixed,
                    'p_contrast':contrast, 'yield_no_expiry':active,
                    'draws_per_step':batch/mixed, 'responses_per_step':512/mixed,
                    'full_contrast_per_step':batch*contrast/mixed,
                    'generated_M':generated/1e6, 'loss_M':generated*active/1e6}
    return results

def old_policy_check():
    """Exact disjoint screen/test using historical groups. This uses a different policy/pool."""
    from token_yield import R9, RL, read, choose
    from tokenizers import Tokenizer
    from jinja2 import Template
    import ast

    step0=R9/'hf/step-0'
    tokenizer=Tokenizer.from_file(str(step0/'tokenizer.json'))
    template=Template((step0/'chat_template.jinja').read_text())
    source=RL.parent/'eval_pr/torchtitan-sft/post_train_eval/reasoning/benchmarks/aime.py'
    instruction=next(ast.literal_eval(n.value) for n in ast.parse(source.read_text()).body
                     if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='MATH_INSTRUCTION')
    lens={}
    for row in read(RL/'math_rl_set_guru_30b_02_08.jsonl'):
        chat=template.render(messages=[{'role':'user','content':row['question']+'\n'+instruction}],add_generation_prompt=True)
        lens[row['id']]=len(tokenizer.encode(chat,add_special_tokens=False).ids)
    groups=[]
    for i in range(120):
        for row in read(R9/'rollouts'/f'step-{i}'/'groups_all.jsonl'):
            size=lens[row['problem_id']]
            g=[]
            for n,y,f in zip(row['lengths'],row['rewards'],row['finish'],strict=True):
                assert n+size<=65536 and (f=='stop' or n+size==65536), (size,n,f)
                g.append(dict(length=n,reward=y,finish=f,prompt_tokens=size))
            assert len(g)==16
            groups.append(g)
    counts,weights=categories(groups)
    # For each possible 4-draw histogram, accumulate probability across all prompts.
    # Retain the expected token totals of each type in the sample without replacement.
    bins=simplex(4)
    hist=np.zeros(len(bins))
    lens4=np.zeros((2,len(bins),5))
    out={'prompts':len(groups)}
    avg=weights/np.maximum(counts,1)[None,:,:]
    obs=np.zeros((2,2,4))
    for h,k in enumerate(bins):
        chance=np.prod([choose(counts[:,j],val) for j,val in enumerate(k)],axis=0)/comb(16,4)
        hist[h]=chance.sum()
        lens4[:,h,:]=np.sum(chance[None,:,None]*k*avg,axis=1)
        if not (k[0] and k[1]):
            continue
        for j,cap in enumerate((32,64)):
            remain=counts-k
            rr=remain[:,0] + (remain[:,2] if j else 0)
            ww=remain[:,1] + (remain[:,3] if j else 0)
            clen=remain*avg[j]
            p=clen[:,0]+(clen[:,2] if j else 0)
            n=clen[:,1]+(clen[:,3] if j else 0)
            for gi,g in enumerate((8,12)):
                mixed=1-(choose(rr,g)+choose(12-rr,g))/comb(12,g)
                both=1-(choose(12-rr,g)+choose(12-ww,g)-choose(12-rr-ww,g))/comb(12,g)
                active=(p*(1-choose(rr-1,g-1)/comb(11,g-1))+n*(1-choose(11-rr,g-1)/comb(11,g-1)))*g/12
                obs[j,gi]+=np.array([mixed,both,clen.sum(1)*g/12,active])@chance
    assert np.isclose(hist.sum(),len(groups)) and np.allclose(lens4.sum(axis=1)*4,weights.sum(axis=1))
    selected=hist[(bins[:,0]>0)&(bins[:,1]>0)].sum()
    out['screened_expected']=selected
    for key,res,powr,nround in [('base',12,0.,750),('fine',17,0.,450)]:
        pred=fit(bins,lens4,res,powr,nround,hist)
        out[key]={}
        for j,cap in enumerate((32,64)):
            for gi,g in enumerate((8,12)):
                name=f's4_{cap}k_g{g}'
                mix,both,total,live=obs[j,gi]
                true={'p_mixed':mix/selected,'p_contrast':both/selected,
                      'mean_reply_tokens':total/(g*selected),'yield_no_expiry':live/total,
                      'generated_M':512*total/(g*mix*1e6),'loss_M':512*live/(g*mix*1e6)}
                out[key][name]={m:[x,pred[name][m]] for m,x in true.items()}
    return out

def run():
    groups,_ = load_answers()
    c, w = categories(groups)
    valid = (c[:,0]>0)&(c[:,1]>0)
    assert valid.sum()==859 and w[0,valid].sum()==46349523
    split = split_review(groups)
    report = {'screened':len(groups),'pool_size':int(valid.sum()),'empirical_holdout':split,
              'note':'Estimates only. Independent completions conditioned on prompt, stable policy, no staleness. s2 only for holdout checks. Repeated prompts allowed across epochs.'}
    for name, grid, power, rounds in (('base',12,0.,750),('edges',12,-0.75,750),('interior',12,0.5,750),('fine',17,0.,450)):
        report[name]=fit(c,w,grid,power,rounds)
    report['old_policy_replay_actual_then_predicted'] = old_policy_check()
    for m in ['base','edges','interior','fine']:
        for k, rec in report[m].items():
            assert 0 < rec['loss_M'] <= rec['generated_M']
            assert np.isclose(rec['generated_M']*rec['yield_no_expiry'],rec['loss_M'])
            assert 0 < rec['p_contrast'] <= rec['p_mixed'] <= 1
        for cap in (32,64):
            o=report[m][f's2_{cap}k_g2']
            test=split[f'screen32_hold{cap}']
            assert abs(o['mean_reply_tokens']/test['mean_generated']-1)<.025
            assert abs(o['p_contrast']-test['contrast_pair_pct']/100)<.01
    return report

if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
