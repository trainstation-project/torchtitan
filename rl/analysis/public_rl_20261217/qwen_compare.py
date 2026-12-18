"""CPU paired comparison. Match exact problem text after removing only the known DAPO wrapper.
For difficulty transfer use the existing project normalized-key match and the training context cap.
"""
import sys, json, csv, hashlib, random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from compare import P, D, load, normalize_integer
HERE=P/'public_rl_20261217'
OUT=HERE/'transfer_10381'
N=10381
RAW=P/'filters/mix11b-19bad46b-seed42-x4-continuous'
pre=r'Solve the following math problem step by step. The last line of your response should be of the form Answer: \boxed{$Answer} where $Answer is the answer to the problem.'
post='Remember to put your answer on its own line after "Answer:".'

def granite():
    cfg=json.loads((RAW/'config.json').read_text())
    assert cfg['revision'].startswith('19bad46b') and cfg['context']==65536 and cfg['samples']==4 and cfg['seed']==42
    path=P/'cpu_filter/v1/keep.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['input_sha256']
    rows=list(load(path))
    random.Random(42).shuffle(rows)
    raw=[{} for _ in range(N)]
    for f in RAW.glob('attempts-*.jsonl'):
        with f.open() as fp:
            for l in fp:
                if not l.endswith('\n'):continue
                x=json.loads(l); i=x['index']
                if i<N:
                    assert rows[i]['id']==x['problem_id']
                    assert raw[i].setdefault(x['slot'],x)==x
    seen={}
    for row,g in zip(rows,raw):
        assert set(g)==set(range(4))
        def counts(total):
            cap=lambda a:32768-a['prompt_tokens'] if total else 32768
            done=[a for a in g.values() if a['finish']=='stop' and a['length']<=cap(a)]
            n=sum(a['reward'] for a in done)
            return [n,len(done)-n,4-len(done),sum(min(a['length'],cap(a)) for a in g.values())/4]
        seen[row['id']]=dict(gt=counts(True),g=counts(False),g64=sum(a['reward'] for a in g.values()))
    assert len(seen)==N and sum(x['gt'][0] for x in seen.values())==24345
    return rows,seen

def qlinks(rows,seen):
    index={(row['question'].strip(),int(row['answer'])):row['id'] for row in rows[:N]}
    assert len(index)==N
    m=json.loads((D/'mathr-info.json').read_bytes())
    assert m['sha']==json.loads((HERE/'revisions.json').read_text())['mathr']['sha']
    meta={i['rfilename']:i for i in m['siblings']}
    matched={}; dup=Counter()
    for src in ('dapo17k','deepmath103k','polaris53k'):
        path=D/f'mathr-data--{src}_labels_mc.jsonl'
        f=meta[f'data/{src}_labels_mc.jsonl']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==f['lfs']['sha256']
        for q in load(path):
            if q.get('is_multiple_choice') or q.get('answer_suspect'):continue
            txt=q['question'].strip()
            if src=='dapo17k':
                txt=txt.removeprefix(pre).removesuffix(post).strip()
            try:ans=normalize_integer(str(q['final_answer']))
            except (ValueError,OverflowError):continue
            idx=index.get((txt,ans))
            if idx is None:continue
            if idx in matched:
                dup[src]+=1
                continue
            assert q['n_samples']==4 and 0<=q['n_correct']<=4 and q['mean_acc']==q['n_correct']/4
            g=seen[idx]
            matched[idx]=[idx,src,q['idx'],q['n_correct'],q['n_length_capped'],q['mean_tokens'],*g['g'],g['gt'][0],g['g64']]
    print('duplicate rows omitted',dup)
    assert len({row[0] for row in matched.values()})==len(matched)
    return list(matched.values())

def summary(part):
    a=np.array([x[3:] for x in part],float)
    q,qt,ql,g,gw,gt,gl,gctx,g64=a.T
    d=25*(g-q)
    rng=np.random.default_rng(42)
    bs=np.concatenate([rng.choice(d,(128,len(d))).mean(1) for _ in range(32)])
    return dict(n=len(part),q=25*q.mean(),gr=25*g.mean(),diff=d.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),
                qpass4=100*(q>0).mean(),gpass4=100*(g>0).mean(),qcut=25*qt.mean(),gcut=25*gt.mean(),qlen=ql.mean(),glen=gl.mean(),
                same_budget_delta=25*(gctx-g).mean(),granite64=25*g64.mean(),granite_higher=int((d>0).sum()),
                qwen_higher=int((d<0).sum()),equal=int((d==0).sum()),corr=np.corrcoef(g,q)[0,1])
def describe(groups,seen):
    a=np.array([seen[k]['gt'] for k in groups if k in seen])
    n,b,c,l=a.T
    return dict(local=len(groups),screened=len(n),accuracy=25*n.mean(),hist=np.bincount(n.astype(int),minlength=5).tolist(),
                zero_pct=100*(n==0).mean(),allcut=int((c==4).sum()),allcorrect_pct=100*(n==4).mean(),contrast=int(((n>0)&(b>0)).sum()),
                contrast_pct=100*((n>0)&(b>0)).mean(),cut=25*c.mean())
def buckets(source,seen):
    pairs=defaultdict(list)
    for r in csv.DictReader(source.open()):
        if r['source']=='OLMo-Think' and 'mixed8' in r['buckets']:tag='O'
        elif r['source']=='community-Qwen' and 'mixed' in r['buckets']:tag='Q'
        else:continue
        pairs[tag,r['granite_id']].append(json.loads(r['published_metadata'])['correct'])
    groups=defaultdict(set)
    for (tag,k),li in pairs.items():
        avg=sum(li)/len(li)
        groups[tag].add(k)
        if (tag=='O' and avg>=4) or (tag=='Q' and avg==3):groups['early'].add(k)
        if tag=='O':groups['O12' if avg<=2 else 'O3' if avg<=3 else 'O45'].add(k)
        else:groups['Q1' if avg<=1 else 'Q2' if avg<=2 else 'Q3'].add(k)
    groups['O&Q']=groups['O']&groups['Q']
    groups['O|Q']=groups['O']|groups['Q']
    groups['sensitivity_gt3_gt2']=groups['O45']|groups['Q3']
    groups['all']=set(seen)
    return {k:describe(v,seen) for k,v in groups.items() if v&seen.keys()}
def run():
    rows,seen=granite()
    part=qlinks(rows,seen)
    outs={'paired':{},'difficulty':buckets(HERE/'matches.csv',seen)}
    for k in ['all','dapo17k','deepmath103k','polaris53k']:
        subset=[r for r in part if k=='all' or r[1]==k]
        if len(subset)>1:outs['paired'][k]=summary(subset)
    for k,d in outs.items():
        for j,stat in sorted(d.items()):print(k,j,*[round(a,2) if isinstance(a,float) else a for a in stat.values()])
    if '--write' in sys.argv:
        OUT.mkdir(exist_ok=True)
        (OUT/'results.json').write_text(json.dumps(outs,indent=2,allow_nan=False)+'\n')
        with (OUT/'pairs.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['id','q_source','q_index','q_right','q_cut','q_mean_tokens','g_right','g_wrong_finished','g_cut','g_mean_tokens','g_total32k_right','g_total64k_right'])
            w.writerows(part)
if __name__=='__main__':run()
