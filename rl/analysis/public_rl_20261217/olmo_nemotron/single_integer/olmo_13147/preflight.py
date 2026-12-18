"""CPU-only provenance and answer checks for the 8038 OLMo rows. Run verify.py first."""
from prepare_source import BASE, ANALYSIS, read, key, RAW, digest, EVAL, SFT, lines, metadata, write_checked
from pathlib import Path
import json
from itertools import combinations,product,permutations
from functools import lru_cache
from fractions import Fraction
def bishops(parity):
    diag={}
    for i,j in product(range(8),repeat=2):
        if (i+j)%2==parity:diag.setdefault(i-j,[]).append((i+j)//2)
    rows=sorted(diag.values(),key=len)
    @lru_cache(None)
    def best(i,occupied,closed):
        if i==len(rows):return 0
        b=best(i+1,occupied,closed)
        for j in rows[i]:
            mask=1<<j
            if mask&closed:continue
            b=max(b,1+best(i+1,occupied|mask,closed|(mask&occupied)))
        for j,k in combinations(rows[i],2):
            mask=(1<<j)|(1<<k)
            if not mask&occupied:b=max(b,2+best(i+1,occupied|mask,closed|mask))
        return b
    return best(0,0,0)

def dispute_checks():
    check={}
    check[27340]=bishops(0)+bishops(1)
    check[8461]=len({n for i,j in combinations(range(-1,12),2) for n in [Fraction(2)**i+Fraction(2)**j] if n<=2018 and n.denominator==1}|{2**j for j in range(11)})
    v=list(product((0,1),repeat=3))
    angles=set()
    for a,b,c in permutations(v,3):
        x=[u-z for u,z in zip(a,b)]
        y=[u-z for u,z in zip(c,b)]
        assert sum(i*j for i,j in zip(x,y))>=0
        angles.add(Fraction(sum(i*j for i,j in zip(x,y))**2,sum(i*i for i in x)*sum(i*i for i in y)))
    check[537]=len(angles)
    s={1}
    for _ in range(3002):
        s={n%10 for n in range(10,100) if n//10 in s and any(n%k==0 for k in (17,19,31))}
    check[28981]=max(s)
    check[29598]=len({x*x%2004 for x in range(1,2005)})+1
    check[3002]=min(7+abs(7+offset) for offset in [-5,5])
    return check

import ast
from collections import Counter
import math,re
import numpy as np

def extras(q):
    if q.startswith("Define M to be the number of ordered triples"):
        vals=list(map(int,re.findall(r'-?\d+',q)))
        if len(vals)!=12: return 'triples',None
        u,v,a,i,b,j,c,k,t,w,z,m=vals
        assert t==0
        bound=u**v
        mod=w**z
        if bound>1000 or m!=1000:return 'triples',None
        def count(p,s):return Counter(p*pow(n,s,mod)%mod for n in range(1,bound+1))
        A,B,C=count(a,i),count(b,j),count(c,k)
        return 'triples',sum(f*g*C[(-x-y)%mod] for x,f in A.items() for y,g in B.items())%m
    if 'solutions m in' in q:
        params=list(map(int,re.findall(r'-?\d+',q)))
        if len(params)!=10:return 'residues',None
        p,one,two,u,v,k,a,b,w,z=params
        assert (one,two)==(1,2) and p==u==w and v==z
        mod=p**v
        if mod>2000000:return 'residues',None
        return 'residues',sum((pow(n,k,mod)+a-b)%mod==0 for n in range(1,mod+1))
    if '[[' not in q:return None,None
    matrices=[np.asarray(ast.literal_eval(s),dtype=np.int64) for s in re.findall(r'\[\[[-0-9,\s\[\]]+\]\]',q)]
    if not matrices:return 'unrecognized',None
    a=matrices[0]
    text=' '.join(q.lower().split())
    if 'eigenvalues' in text:
        if 'sum of absolute values' not in text:return 'eigen',None
        x=np.abs(np.linalg.eigvals(a)).sum()
        return 'eigen',round(x) if abs(round(x)-x)<1e-6 else None
    if 'inverse' in text:
        f=re.search(r'1/(\d+)',text)
        if not f:return 'inverse_scale',None
        b=np.linalg.inv(a.astype(float))*int(f[1])
        if 'largest absolute value' in text:
            candidates=b[np.isclose(np.abs(b),np.abs(b).max())]
            if len(set(round(float(x),6) for x in candidates))>1:return 'inverse_tie',None
            y=candidates[0]
        elif 'trace' in text:y=np.trace(b)
        elif 'position' in text:
            i,j=map(int,re.search(r'position \((\d+), (\d+)\)',text).groups())
            if min(i,j)<1 or i>b.shape[0] or j>b.shape[1]:return 'inverse_index',None
            y=b[i-1,j-1]
        elif 'sum of absolute' in text:y=np.abs(b).sum()
        elif 'sum of all' in text:y=b.sum()
        else:return 'inverse_unspecified',None
        return 'inverse',round(y) if abs(y%1-.5)>1.e-7 else None
    if 'mod 1000' in text or 'modulo 1000' in text:
        d=np.linalg.det(a)
        return 'det',round(d)%1000 if abs(round(d)-d)<1.e-4 else None
    if 'sum of' in text:
        exp=re.search(r'(?:a\^|the )(\d+)(?:st|nd|rd|th)?(?: power)?',text)
        if len(matrices)==2:b=a@matrices[1]
        elif exp and 1<=int(exp[1])<=8:b=np.linalg.matrix_power(a,int(exp[1]))
        else:return 'matrix_power',None
        if 'absolute' in text:b=np.abs(b)
        return 'product' if len(matrices)>1 else 'power',int(b.sum())
    return 'other',None


def run():
    meta=json.loads((BASE/'source_metadata.json').read_text())
    summary=json.loads((BASE/'summary.json').read_text())
    for p in [RAW,EVAL,*SFT.glob('*.parquet'),*[ANALYSIS/'cpu_filter'/n for n in ('rules.py','matching.py','prompt_format.py')]]:
        assert digest(p)==meta['inputs'][p.name]
    for p in [BASE/'source.jsonl',BASE.parent/'filter_olmo.py',BASE/'prepare_source.py',BASE/'numeric_checks.py',BASE/'screen.py']:
        assert digest(p)==summary['inputs'][p.name]
    for p in [BASE/(n+'.jsonl') for n in summary['outputs']]:
        assert digest(p)==summary['outputs'][p.stem]
    train=read(BASE/'keep.jsonl')
    chat=read(BASE/'chat.jsonl')
    audit={r['id']:r for r in read(BASE/'audit.jsonl') if r['status']=='keep'}
    cur={key(r['question']):r for r in train}
    assert len(cur)==len(audit)==len(train)==len(chat)==8038
    old_file=ANALYSIS/'cpu_filter/v1/keep.jsonl'
    old={r['id']:r for r in read(old_file)}
    link={i:cur[key(x['question'])] for i,x in old.items() if key(x['question']) in cur}
    disputes={x['id']:(i,old[i]['answer']) for i,x in link.items() if x['answer']!=old[i]['answer']}
    assert len(disputes)==9 and not set(old).intersection(audit)
    proof=dispute_checks()
    assert proof=={27340:20,8461:66,537:5,28981:9,29598:337,3002:9}
    # Decisions apply to these particular question IDs, pinned by the input hashes above.
    reasons={
        7171:('counterexample','Radius r=1/sqrt(3), center (r,r), diameter of slope -1, arc toward the origin. The half disk lies in the quadrant with norm squared <=3r^2. This yields 120A/pi=20, exceeding 15.'),
        11000:('inconsistent','If 3 divides k then 1/k cannot have a terminating decimal expansion.'),
        8234:('ambiguous','The original integer domain allows 0. The edit instead asks for a positive integer.'),
        3002:('counterexample','A=0,B=7,C=2,P=A gives 9. The question does not impose the order A-B-C, which yields the label 19.'),
        28981:('counterexample','Reachability of final digits over 3002 transitions gives a maximum of 9.'),
        27340:('counterexample','Exact diagonal DP on each color gives 10+10 bishops.'),
    }
    rejected={}
    checked={}
    outcomes=[]
    for r in train:
        i,q,a=r['id'],r['question'],int(r['answer'])
        rec=audit[i]
        if rec['numeric_check']:
            assert int(rec['computed'])==a
            checked[i]='prior_'+rec['numeric_check']
        if i in disputes:
            old_id,old_answer=disputes[i]
            n=int(i[-5:])
            ev=dict(id=i,old_id=old_id,old_answer=old_answer,answer=r['answer'],computed=proof.get(n))
            if n in reasons:
                reason,detail=reasons[n]
                rejected[i]=dict(reason=reason,detail=detail,old_id=old_id,old_answer=old_answer)
                ev['decision']='exclude'
            else:
                assert n in {8461,537,29598} and proof[n]==a
                checked[i]='cross_source_recomputed'
                ev['decision']='keep'
            outcomes.append(ev)
        if rec['numeric_check'] or not rec['source'].endswith('OMEGA'):
            continue
        family,x=extras(q)
        if family is None:
            continue
        if x is not None:
            assert x==a,(i,q,x,a)
            checked[i]=family
        elif family=='eigen':
            mat=np.asarray(ast.literal_eval(re.search(r'\[\[[-0-9,\s\[\]]+\]\]',q)[0]))
            val=float(np.abs(np.linalg.eigvals(mat)).sum())
            assert abs(round(val)-val)>.005 and round(val)==a and 'round' not in q.lower()
            rejected[i]=dict(reason='unstated_rounding',detail=f'Sum of eigenvalue magnitudes is approximately {val:.6f}. The question does not request rounding.')
        else:
            assert family=='inverse'
            y={'olmo_math_15307':'-10.5','olmo_math_17204':'7.5','olmo_math_20620':'-7.5'}[i]
            rejected[i]=dict(reason='rounding_tie',detail=f'Exact result {y}. No tie-breaking rule specified.')
    assert len(rejected)==46 and not set(rejected).intersection(checked)
    kept=[r for r in train if r['id'] not in rejected]
    chats=[r for r in chat if r['id'] not in rejected]
    quarantine=[dict(**r,**rejected[r['id']]) for r in train if r['id'] in rejected]
    assert len(kept)==len(chats)==7992
    assert all(r['id']==c['id'] and r['answer']==c['reference'] for r,c in zip(kept,chats,strict=True))
    # Keep original bytes as well as row order. verify.py tests this superset.
    hashes={}
    for orig,name,rows in [('keep','checked_keep',kept),('chat','checked_chat',chats)]:
        raw=''.join(line for line in (BASE/(orig+'.jsonl')).read_text().splitlines(True)
                    if json.loads(line)['id'] not in rejected)
        assert raw==lines(rows)
        hashes[name]=write_checked(name+'.jsonl',raw)
    hashes['preflight_review']=write_checked('preflight_review.jsonl',lines(quarantine))
    report=dict(inputs={p.name:digest(p) for p in (BASE/'summary.json',BASE/'verified.json',old_file,Path(__file__))},
                outputs=hashes,original_size=len(train),candidate_size=len(kept),
                within_0_999=sum(0<=int(r['answer'])<=999 for r in kept),
                sources=Counter(r['source'] for r in kept),legacy_normalized_matches=len(link),
                legacy_id_overlap=0,conflicts=outcomes,exclusions=Counter(v['reason'] for v in rejected.values()),
                recomputed=len(checked),recomputed_by_type=Counter(checked.values()))
    print(metadata(report))
    write_checked('preflight_report.json',metadata(report))


if __name__=='__main__':
    run()
