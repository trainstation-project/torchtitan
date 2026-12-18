"""Build a fresh, offline CPU-only view of the existing mathematical RL candidates."""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from datetime import datetime,timezone
from pathlib import Path
import pyarrow.parquet as pq
from rules import detect, tokens
from prompt_format import cleaned, messages, INSTRUCTION, RESIDUE
from matching import Benchmarks, deduplicate

BASE=Path(__file__).resolve().parent
RL=BASE.parents[1]
ROOT=RL.parent
CAND=RL/'math_candidates.jsonl'
GURU=RL/'math_rl_set_guru_30b_02_08.jsonl'
EVAL=BASE/'reference/eval_prompts.jsonl'
SFT=ROOT/'sft/data_math_speciale_k4_v1'
POLICY=('keep','review','reject')

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    with p.open(encoding='utf-8') as f:return [json.loads(l) for l in f]

def dump(p, data):
    with p.open('x',encoding='utf-8') as f:
        for row in data:
            print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=f)

def sft_rows():
    files=sorted(SFT.glob('*.parquet'))
    if not files:raise FileNotFoundError(SFT)
    seen=set()
    for p in files:
        table=pq.read_table(p,columns=['problem'],use_threads=False)
        for idx,s in enumerate(table.column(0).to_pylist()):
            if s in seen:continue
            seen.add(s)
            yield p.name+'#'+str(idx),s
    print('distinct SFT statements',len(seen),flush=True)

def write_results(out,rows,prior,audits,inputs,edits):
    def clean_record(r):
        return dict(r,question=edits[r['id']]['after']) if r['id'] in edits else r
    dump(out/'prompt_edits.jsonl',edits.values())
    source=defaultdict(Counter)
    counts=Counter()
    flags=Counter()
    primary=Counter()
    for r in rows:
        i=r['id']
        a=audits[i]
        counts[a.status]+=1
        source[r['source']][a.status]+=1
        flags.update(a.reject+a.review)
        if a.reject or a.review:primary[(a.reject+a.review)[0]]+=1
    for tag in POLICY:
        dump(out/(tag+'.jsonl'),(clean_record(r) if tag=='keep' else r for r in rows if audits[r['id']].status==tag))
    dump(out/'chat.jsonl',({'id':r['id'],'messages':messages(clean_record(r)['question']),'reference':r['answer']}
                           for r in rows if audits[r['id']].status=='keep'))
    dump(out/'rl9_keep.jsonl',(clean_record(r) for r in prior if audits[r['id']].status=='keep'))
    prior_ids={r['id'] for r in prior}
    with (out/'audit.csv').open('x',encoding='utf-8-sig',newline='') as a, (out/'review.csv').open('x',encoding='utf-8-sig',newline='') as b:
        audit=csv.writer(a); queue=csv.writer(b)
        header=['id','source','in_rl9_pool','format_edit','status','primary','reject_flags','review_flags','evidence']
        audit.writerow(header)
        queue.writerow(header+['answer','question'])
        def excel(s):
            return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s
        for r in rows:
            i=r['id']; x=audits[i]
            rec=[i,r['source'],int(i in prior_ids),int(i in edits),x.status,(x.reject+x.review+[''])[0],
                 '|'.join(x.reject),'|'.join(x.review),json.dumps(x.evidence,sort_keys=True,ensure_ascii=False)]
            audit.writerow(rec)
            if x.status=='review': queue.writerow(rec+[r['answer'],excel(r['question'])])
    with (out/'sources.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['source','input',*POLICY])
        for src,s in sorted(source.items()):
            w.writerow([src,sum(s.values()),*(s[k] for k in POLICY)])
    rl9=Counter(audits[i].status for i in prior_ids)
    summary=dict(utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),inputs=inputs,
                 code={n:digest(BASE/n) for n in ('rules.py','matching.py','build.py','prompt_format.py')},
                 instruction=INSTRUCTION,edits=Counter(audits[i].status for i in edits),
                 rl9_edits=Counter(audits[i].status for i in edits if i in prior_ids),
                 totals=counts,rl9=rl9,primary=primary,all_flags=flags,by_source=source,
                 files={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('totals',counts,'RL9',rl9,flush=True)
    print('primary',primary,flush=True)

def verify(out):
    meta=json.loads((out/'summary.json').read_text())
    for f,h in meta['files'].items():
        if digest(out/f)!=h:raise ValueError(f)
    for f,h in meta['code'].items():
        if digest(BASE/f)!=h:raise ValueError('code changed: '+f)
    refs={r['id']:r for r in read(CAND)}
    seen={}
    for category in POLICY:
        for row in read(out/(category+'.jsonl')):
            i=row['id']
            expected=refs[i]
            if category=='keep':
                q=cleaned(expected['question'])[0]
                if cleaned(q)[0]!=q:raise ValueError('non-idempotent prompt edit '+i)
                expected=dict(expected,question=q)
            if i in seen or expected!=row:raise ValueError(i)
            seen[i]=category
    if refs.keys()!=seen.keys() or Counter(seen.values())!=meta['totals']:raise ValueError('partition mismatch')
    if [dict(r,question=cleaned(r['question'])[0]) for r in read(GURU) if seen[r['id']]=='keep']!=read(out/'rl9_keep.jsonl'):raise ValueError('RL9 mismatch')
    with (out/'chat.jsonl').open() as h,(out/'keep.jsonl').open() as f:
        for row,chat in zip(map(json.loads,f),map(json.loads,h),strict=True):
            if chat!={'id':row['id'],'messages':messages(row['question']),'reference':row['answer']}:
                raise ValueError('chat mismatch '+row['id'])
            if chat['messages'][0]['content'].count(r'\boxed')!=1:raise ValueError('extra box')
    with (out/'audit.csv').open(encoding='utf-8-sig') as f:
        for row,i in zip(csv.DictReader(f),refs,strict=True):
            if row['id']!=i or seen[i]!=row['status'] or (row['primary']=='')!=(seen[i]=='keep'):
                raise ValueError('audit mismatch '+i)
    print('Verified source rows and output hashes',len(seen),flush=True)

def run(out):
    if out.exists():raise FileExistsError(out)
    inputs={p.name:digest(p) for p in [CAND,GURU,EVAL]}
    if list(inputs.values())!=['dc9e5f146965e5518ce588f59a819780119bf602122c583baa80d37dbf7400a1',
        'f77bda501c74fad4b726bfabdd7f8839cd95c23deb4f6555b11305a766a0cbc0',
        json.loads((EVAL.parent/'sources.json').read_text())['sha256']]:
        raise RuntimeError('unexpected pool or evaluation set')
    data,prior=read(CAND),read(GURU)
    refs=Benchmarks(read(EVAL))
    audits={}; edits={}; current=[]
    for row in data:
        q,removed=cleaned(row['question'])
        if removed:
            edits[row['id']]=dict(id=row['id'],before=row['question'],after=q,removed=removed)
        current.append(dict(row,question=q))
        a=detect(q)
        if len(q)<30:a.flag('short_after_edit',len(q))
        if (m:=RESIDUE.search(q)):a.flag('format_conflict',m.group()[:90])
        refs.compare(q,tokens(q),a)
        audits[row['id']]=a
        if len(audits)%30000==0: print('checked',len(audits),flush=True)
    if len(audits)!=len(data):raise ValueError('duplicate input ID')
    print('checking SFT, format and near matches',flush=True)
    deduplicate(current,audits,sft_rows())
    with tempfile.TemporaryDirectory(prefix='.checking-',dir=out.parent) as temp:
        folder=Path(temp)
        write_results(folder,data,prior,audits,inputs,edits)
        verify(folder)
        if out.exists():raise FileExistsError(out)
        folder.rename(out)
    print('saved',out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.verify:verify(args.output)
    else:run(args.output)

