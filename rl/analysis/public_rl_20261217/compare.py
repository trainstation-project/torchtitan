"""Cross-check published RL data against frozen Granite-3B outcomes. CPU, no changes to training."""
from pathlib import Path
import json, csv, sys, hashlib, os
import pyarrow.parquet as pq
P=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(P/'cpu_filter'),str(P.parent/'grpo/rl10')]
from audit_screen import normalize_integer
from rules import tokens
from collections import Counter,defaultdict
D=Path(os.environ.get('PUBLIC_RL_CACHE','/tmp/shuo-rl-public-20261217'))
snap=P/'filters/data-32k-9583'
def load(path):
    with path.open() as stream:
        for line in stream:yield json.loads(line)
def key(q):
    return hashlib.sha256('\x1f'.join(tokens(q)).encode()).digest()
def src(name):
    if name=='OLMo-Think':
        for j,r in enumerate(load(D/'dolci_math.jsonl')):
            n=r['total_rollouts']; a=r['total_correct_rollouts']; p=r['passrate']
            assert n in range(9) and 0<=a<=n and (n==0 or abs(a/n-p)<1e-6)
            assert r['prompt'].startswith('user: ') and r['dataset']==['math']
            yield r['prompt'][6:].strip(),r['ground_truth'][0],dict(correct=a,draws=n,rate=p,source=r['original_dataset'])
    elif name=='OLMo-Zero':
        for r in pq.read_table(next(D.glob('dolciz*parquet')),columns=['prompt','ground_truth']).to_pylist():
            yield r['prompt'],r['ground_truth'],{}
    elif name=='Skywork':
        for batch in pq.ParquetFile(next(D.glob('sky*parquet'))).iter_batches(batch_size=4096):
            for r in batch.to_pylist():
                a=json.loads(r['reward_model']['ground_truth']); h=r['extra_info']['model_difficulty']
                yield r['prompt'][0]['content'],a[0] if len(a)==1 else None,{k.split('-')[-1]:v for k,v in h.items()}
    elif name=='community-Qwen':
        for r in load(D/'mathr-data--math_rl_final.jsonl'):
            q=r['prompt'][0]['content'].removeprefix(r'Solve the following math problem step by step. The last line of your response should be of the form Answer: \boxed{$Answer} where $Answer is the answer to the problem.').strip()
            for tail in ['Remember to put your answer on its own line after "Answer:".',r'Please reason step by step, and put your final answer within \boxed{}.']:
                q=q.removesuffix(tail)
            yield q.strip(),r['label'],dict(correct=r['qwen_n_correct'],cut=r['qwen_n_length_capped'],verdict=r['glm_verdict'],source=r['source'])
    elif name in ('AceReason','Cascade'):
        rows=load(D/'acenm-math.jsonl') if name=='AceReason' else json.loads((D/'casca-math.json').read_text())
        for r in rows:yield r['problem'],r['answer'],{}
    else:raise ValueError(name)
def subsets(name,s):
    v=['all']
    if name=='OLMo-Think':
        if s['draws']>0 and s['correct']>0:v.append('positive')
        if s['draws']==8:
            v.append('n8')
            if s['correct']>0:v.append('mixed8')
    if name=='Skywork':
        for model in ('1.5B','7B','32B'):
            if s.get(model) is not None and 0<s[model]<16:v.append('filtered'+model)
    if name=='community-Qwen' and 0<s['correct']<4:
        v.append('mixed')
        if s['cut']==0 and s['verdict']=='confirmed':v.append('mixed_complete_confirmed')
    return v
def calc(save=False):
    pool=defaultdict(list)
    for r in load(P/'cpu_filter/v1/keep.jsonl'):
        pool[key(r['question'])].append((r['id'],int(r['answer'])))
    seen={r['id']:r['category']=='complete_pair' for r in load(snap/'breakdown.jsonl')}
    premium=set(r['id'] for r in load(snap/'candidates.jsonl'))
    assert len(seen)==9583 and len(premium)==753
    sums={}; linked=[]
    for name in ('OLMo-Think','OLMo-Zero','Skywork','Cascade','AceReason','community-Qwen'):
        stats=defaultdict(Counter); match=defaultdict(set); integer=defaultdict(set)
        for j,(q,g,sc) in enumerate(src(name)):
            labels=subsets(name,sc)
            for tag in labels:stats[tag]['rows']+=1
            if g is None:continue
            try:a=normalize_integer(str(g))
            except (OverflowError,ValueError):continue
            if a is None:continue
            k=key(q)
            for tag in labels:
                stats[tag]['integer_rows']+=1
                integer[tag].add((k,a))
            for id_,val in pool.get(k,[]):
                if val!=a:continue
                for tag in labels:match[tag].add(id_)
                linked.append([id_,name,j,'+'.join(labels),json.dumps(sc,ensure_ascii=False,sort_keys=True)])
        sums[name]={}
        for tag,st in stats.items():
            ids=match[tag]
            screened=ids&seen.keys()
            st.update(distinct_integer=len(integer[tag]),matched=len(ids),screened=len(screened),contrast=sum(seen[x] for x in screened),priority=len(premium&ids))
            print(name,tag,*st.values(),flush=True)
            sums[name][tag]=dict(st)
    if save:
        loc=P/'public_rl_20261217'
        def put(f,body):
            if not (loc/f).exists():
                with (loc/f).open('x') as fp:fp.write(body)
            assert (loc/f).read_text()==body
        import io
        io1=io.StringIO(newline='')
        wr=csv.writer(io1,lineterminator='\n')
        wr.writerow(['granite_id','source','row_in_math_split','buckets','published_metadata'])
        wr.writerows(linked)
        put('matches.csv',io1.getvalue())
        put('counts.json',json.dumps(sums,indent=2)+'\n')
    return sums
if __name__=='__main__':calc('--write' in sys.argv)
