"""Estimate re-sampled response-token yield from four draws, and validate by disjoint replay."""
import csv
import hashlib
import json
import math
from pathlib import Path
from itertools import product

import numpy as np

P = Path(__file__).resolve().parent
RL = P.parent
SCREEN = P/'filters/mix11b-19bad46b-seed42-x4-mixed2000'
R9, = (RL/'grpo/runs').glob('*-RL9-*')
FITS = ('flat', 'edges', 'interior')
SELECT = ('none', 'mixed4', 'contrast4')


def read(f):
    with f.open() as fp:
        return list(map(json.loads, fp))


def verify(f,checksum):
    with f.open('rb') as fp:
        assert hashlib.file_digest(fp,'sha256').hexdigest()==checksum


def aggregate(rows):
    # One prompt contributes counts and token lengths for correct, finished wrong and truncated.
    counts, weights = [], []
    for r in rows:
        ns=[0]*3
        lens=[0]*3
        for y,f,l in zip(r['rewards'],r['finish'],r['lengths'],strict=True):
            assert f in ('stop','length') and y in (0,1) and not (y and f=='length')
            j=0 if y else (1 if f=='stop' else 2)
            ns[j]+=1
            lens[j]+=l
        counts.append(ns)
        weights.append(lens)
    return np.array(counts,dtype=int),np.array(weights,dtype=float)


def screen():
    done=json.loads((SCREEN/'DONE.json').read_text())
    verify(SCREEN/'outcomes.jsonl',done['outcomes_sha256'])
    scored=sorted(read(SCREEN/'outcomes.jsonl'),key=lambda r:r['index'])[:done['prefix']]
    assert [r['index'] for r in scored]==list(range(8306))
    cross=P/'dapo_math_17k/overlap'
    verify(cross/'exact_pool.jsonl',json.loads((cross/'summary.json').read_text())['hashes']['exact_pool.jsonl'])
    dapo={r['id'] for r in read(cross/'exact_pool.jsonl')}
    subset=[r for r in scored if r['problem_id'] in dapo]
    assert len(subset)==1072
    return scored,subset


def replay4(rows):
    c,w=aggregate(rows)
    assert np.all(c.sum(axis=1)==4)
    keep=(c[:,0]>0)&(c[:,0]<4)
    contrast=keep&(c[:,1]>0)
    out={}
    for name,sel in zip(SELECT,[np.ones(len(c),bool),keep,contrast]):
        total=w[sel].sum()
        live=w[sel&keep,:2].sum()
        out[name]=dict(n=int(sel.sum()),total=int(total),used=int(live),yield_pct=100*live/total,
                       cut_pct=100*w[sel,2].sum()/total)
    return out


def grid(n):
    return np.array([(i,j,n-i-j) for i in range(n+1) for j in range(n-i+1)],int)


def choose(n,k):
    # n,k small. Invalid combinations contribute zero.
    if k==0:
        return (n>=0).astype(float)
    return np.prod([np.maximum(0,n-i)/(i+1) for i in range(k)],axis=0)


def focal_observations(rows):
    # Conditional on a token's status, count outcomes of three OTHER replies from the same prompt.
    # For G16 use the exact average over all four-answer subsamples via hypergeometric probabilities.
    c,w=aggregate(rows)
    m=int(c[0].sum())
    assert np.all(c.sum(axis=1)==m)
    obs=[]
    for j in range(3):
        other=c-np.eye(3,dtype=int)[j]
        bins=[]
        for ks in grid(3):
            prob=np.prod([choose(other[:,a],k) for a,k in enumerate(ks)],axis=0)/math.comb(m-1,3)
            bins.append(prob@w[:,j])
        obs.append(bins)
    assert np.allclose(np.sum(obs,axis=1),w.sum(axis=0))
    return np.array(obs)


def fit(rows):
    """Token-weighted nonparametric mixtures. Vary initial mass at edges for sensitivity."""
    obs=focal_observations(rows)
    status=obs.sum(axis=1)
    obs=obs/status[:,None]
    p=grid(40)/40
    mat=np.array([np.prod(p**ks,axis=1)*6/math.prod(math.factorial(k) for k in ks) for ks in grid(3)])
    assert np.allclose(mat.sum(axis=0),1)
    result={}
    for name,power in zip(FITS,[0,-.75,.5]):
        base=np.prod(p+0.0125,axis=1)**power
        masses=np.tile(base/base.sum(),(3,1))
        for _ in range(1200):
            masses *= (obs/np.maximum(masses@mat.T,1e-18))@mat
        assert np.allclose(masses.sum(axis=1),1)
        token_mass=status[:,None]*masses
        pc,pw,pt=p.T
        out={}
        # Probability of an independent four-draw screening event. Never recycle its completions.
        for sel,prob in zip(SELECT,[np.ones_like(pc),1-pc**4-(1-pc)**4,1-(1-pc)**4-(1-pw)**4+pt**4]):
            assert prob.min()>-1e-8
            selected=token_mass*prob
            den=selected.sum()
            out[sel]={}
            for g in (4,8,12,16):
                # For a finished positive, at least one other negative is needed; vice versa for a finished negative.
                active=selected[0]@(1-pc**(g-1))+selected[1]@(1-(1-pc)**(g-1))
                out[sel][str(g)]=100*active/den
        result[name]=out
    return result


def split_check(rows,g):
    """Exact disjoint 4-screen + G-train holdout, averaged over random assignments of the 16 draws."""
    c,w=aggregate(rows)
    assert 4+g<=16 and np.all(c.sum(axis=1)==16)
    def selected(a,b,t,m):
        return np.array([np.ones(len(a)),1-(choose(a,4)+choose(b+t,4))/math.comb(m,4),
                         1-(choose(b+t,4)+choose(a+t,4)-choose(t,4))/math.comb(m,4)])
    den=num=np.zeros(3)
    for j in range(3):
        a,b,t=(c-np.eye(3,dtype=int)[j]).T
        pr=selected(a,b,t,15)
        den=den+pr@w[:,j]
        if j==2:
            continue
        # Inclusion/exclusion for all the other g-1 training draws matching the focal reward.
        if j==0:
            same=choose(a,g-1)/math.comb(15,g-1)*selected(a-g+1,b,t,16-g)
        else:
            # Select any screen first. The other g-1 draws must all be negative.
            same=np.zeros_like(pr)
            for ca,cb,ct in grid(4):
                p=choose(a,ca)*choose(b,cb)*choose(t,ct)/math.comb(15,4)
                p*=choose(b+t-cb-ct,g-1)/math.comb(11,g-1)
                same+=np.array([1,0<ca<4,ca>0 and cb>0])[:,None]*p
        num=num+(pr-same)@w[:,j]
    return dict(zip(SELECT,num/den*100))


def rl9():
    rows=[]
    active=filtered=0
    for i in range(120):
        folder=R9/'rollouts'/f'step-{i}'
        incoming=read(folder/'groups_all.jsonl')
        draws=json.loads((folder/'batch.json').read_text())['draws']
        chosen=[r for r in incoming if r['draw'] in draws]
        assert len(chosen)==16
        _,w=aggregate(chosen)
        assert w[:,:2].sum()==json.loads((folder/'metrics.json').read_text())['train/response_tokens']
        active+=int(w[:,:2].sum())
        filtered+=int(w.sum())
        rows+=incoming
    c,w=aggregate(rows)
    ideal=w[(c[:,0]>0)&(c[:,0]<16),:2].sum()
    return rows,dict(total=int(w.sum()),filtered=filtered,active=active,over_active=100*active/w.sum(),
                     within=100*active/filtered,no_expiry=100*ideal/w.sum(),expiry_factor=active/ideal)


def k2():
    with (P/'k2-horizon-3.7b-setup.csv').open() as fp:
        hist=list(csv.DictReader(fp))
    assert len(hist)==2549
    out={}
    for name,lo,hi in [('all',1,2549),('early',1,1009),('late',1012,2549),('last120',2430,2549)]:
        steps=complete=active=total=nfiltered=nraw=live_samples=0
        for row in hist:
            if not lo<=int(row['rollout/step'])<=hi:continue
            f=int(row['agent/train_batch_filtered_n_samples'])
            a=int(row['agent/train_batch_loss_active_n_samples'])
            t=float(row['rollout/truncated_ratio'])*f
            cap=int(row['rollout/response_len/max'])
            assert f==512 and f-a==t and (not t or cap in (32768,65536))
            length=float(row['rollout/response_len/mean'])*f
            assert length.is_integer() and length>=t*cap
            active+=int(length-t*cap)
            total+=int(length)
            steps+=1
            if row['agent/true_reward_unfiltered_allshards_n_samples']:
                nraw+=int(row['agent/true_reward_unfiltered_allshards_n_samples'])
                nfiltered+=f
                live_samples+=a
                complete+=1
        ratio=nraw/nfiltered-1
        out[name]=dict(steps=steps,n_with_raw=complete,nraw=nraw,filtered_samples_paired=nfiltered,
                       filtered_tokens=total,live_tokens_est=active,within_pct=100*active/total,
                       live_samples_paired=live_samples,active_sample_pct=100*live_samples/nraw,
                       estimated_yield_pct={str(v):100*active/total/(1+ratio*v) for v in (.5,1,1.5)})
    return out


def main():
    all_rows,dapo=screen()
    history,measured=rl9()
    refs={'all':all_rows,'dapo':dapo,'rl9':history}
    report=dict(k2=k2(),rl9=measured,replay4={k:replay4(v) for k,v in refs.items() if k!='rl9'},
                estimates={k:fit(v) for k,v in refs.items()},validation={str(g):split_check(history,g) for g in (8,12)})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

