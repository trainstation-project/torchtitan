"""Fixed-size model scoring. Same vLLM engine, tokenizer, math grader and context as RL."""
import argparse, collections, fcntl, os, random, subprocess, sys
from common import *
INPUT=G.parent/'analysis/cpu_filter/v1/keep.jsonl'
OUTPUT=G.parent/'analysis/filters'
SEED=42

def config(args):
    info=get(RUN/'model.json')
    if (info['model'],info['revision'])!=(MODEL,REV):
        raise RuntimeError('unexpected model revision')
    if not 1<=args.samples<=SIZE or args.limit is not None and args.limit<=0:
        raise ValueError('choose 1–16 samples and positive limit')
    return dict(model=MODEL,revision=REV,step0_sha256=info['step0_sha256'],
        context=CONTEXT,samples=args.samples,temperature=1.,top_p=1.,seed=SEED,
        input_sha256=digest(INPUT),limit=args.limit,grader_sha256=digest(HERE/'engine.py'))

def inputs(cfg):
    with INPUT.open() as f: rows=list(map(json.loads,f))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate question')
    random.Random(cfg['seed']).shuffle(rows)
    return rows[:cfg['limit']]

def worker(path):
    from engine import make,generate,verify
    cfg=get(path/'config.json')
    llm=make(policy(0))
    try:
        verify(llm,policy(0))
        todo=get(path/f"todo-{os.environ['FILTER_RANK']}.json")
        with (path/f"part-{os.environ['FILTER_RANK']}.jsonl").open('a') as f:
            for offset in range(0,len(todo),2):
                pairs=todo[offset:offset+2]
                results=generate(llm,[p for i,p in pairs],[9000000+i*SIZE for i,p in pairs],size=cfg['samples'])
                for (i,p),(_,samples) in zip(pairs,results,strict=True):
                    rewards=[int(x[3]) for x in samples]
                    row=dict(run=path.name,problem_id=p['id'],source=p['source'],answers=len(samples),
                        rewards=rewards,finish=[x[2] for x in samples],lengths=[len(x[0]) for x in samples],
                        pass_rate=sum(rewards)/len(samples))
                    f.write(json.dumps(row)+'\n')
                    f.flush()
    finally:
        llm.llm_engine.engine_core.shutdown()

class Stats:
    def __init__(self,total):
        self.total=total
        self.count=collections.Counter()
        self.sources=collections.defaultdict(collections.Counter)
    def add(self,row):
        s=row['rewards'];n=len(s);correct=sum(s);cut=row['finish'].count('length')
        finished=n-cut
        local=dict(prompts=1,answers=n,correct=correct,cut=cut,tokens=sum(row['lengths']),
            mixed=int(0<correct<n),contrast=int(0<correct<finished),all_right=int(correct==n),no_right=int(not correct))
        self.count.update(local)
        self.sources[row['source']].update(local)
    def metrics(self):
        c=self.count
        n=c['prompts'];a=c['answers']
        if not n:return {}
        out={'screen/prompts':n,'screen/answers':a,'screen/progress':n/self.total,
             'screen/reward':c['correct']/a,'screen/cut_fraction':c['cut']/a,
             'screen/mean_length':c['tokens']/a,'screen/tokens':c['tokens']}
        if a>c['cut']:out['screen/finished_accuracy']=c['correct']/(a-c['cut'])
        for k in ['mixed','contrast','all_right','no_right']:
            out['screen/'+k+'_fraction']=c[k]/n
        for name,g in self.sources.items():
            prefix='source/'+name.replace('/','_')
            out[prefix+'_reward']=g['correct']/g['answers']
            out[prefix+'_cut']=g['cut']/g['answers']
            out[prefix+'_prompts']=g['prompts']
        return out

def track(path,cfg):
    key=Path('/root/.wandb_key')
    if key.is_file():os.environ.setdefault('WANDB_API_KEY',key.read_text().strip())
    if not os.getenv('WANDB_API_KEY') and os.getenv('WANDB_MODE')!='offline':
        raise RuntimeError('W&B credentials required for screening telemetry')
    import wandb
    wb=wandb.init(project='granite-math-rl',job_type='screen',name=path.name,id=path.name,
                  dir=str(path),config=cfg,resume='allow',save_code=False)
    wb.define_metric('screen/prompts')
    wb.define_metric('*',step_metric='screen/prompts')
    return wb

def run(path,cfg,rows,gpus):
    if (path/'config.json').exists() and get(path/'config.json')!=cfg:
        raise RuntimeError('screen configuration changed')
    put(path/'config.json',cfg)
    allowed={r['id'] for r in rows}
    done={};stats=Stats(len(rows))
    def consume(line):
        row=json.loads(line);key=row['problem_id']
        if key not in allowed or key in done or row['run']!=path.name or row['answers']!=cfg['samples']:
            raise ValueError('duplicate or wrong screen data')
        done[key]=row;stats.add(row)
    for part in sorted(path.glob('part-*.jsonl')):
        # Ignore only a partial last write from an interrupted worker, preserving it separately.
        with part.open('rb+') as f:
            while line:=f.readline():
                if not line.endswith(b'\n'):
                    part.with_suffix(f'.partial-{time.time_ns()}').write_bytes(line)
                    f.truncate(f.tell()-len(line));break
                consume(line)
    pending=[(i,r) for i,r in enumerate(rows) if r['id'] not in done]
    if not pending and (path/'outcomes.jsonl').is_file():return
    if digest(policy(0)/'model.safetensors')!=cfg['step0_sha256']:raise ValueError('wrong Step 0')
    wb=track(path,cfg)
    children=[];streams=[];failure=True
    start=time.monotonic();initial=stats.count['tokens']
    try:
        for i,gpu in enumerate(gpus[:len(pending)]):
            put(path/f'todo-{i}.json',pending[i::len(gpus)])
            fp=(path/f'part-{i}.jsonl').open('a+')
            fp.seek(0,2);streams.append(fp)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HIP_VISIBLE_DEVICES=gpu,
                     FILTER_RANK=str(i),HF_HOME=str(ROOT/'hf'),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',
                     TOKENIZERS_PARALLELISM='false')
            env.pop('WANDB_API_KEY',None)
            with (path/f'worker-{i}.log').open('a') as logf:
                children.append(subprocess.Popen(['/usr/bin/python3','-u',str(HERE/'screen_mix.py'),'--worker',str(path)],
                                env=env,stdout=logf,stderr=subprocess.STDOUT))
        last=-1
        while True:
            status=[p.poll() for p in children]
            for fp in streams:
                while True:
                    pos=fp.tell();line=fp.readline()
                    if not line.endswith('\n'):
                        fp.seek(pos);break
                    consume(line)
            finished=all(v is not None for v in status)
            if len(done)>0 and len(done)!=last or finished:
                metrics=stats.metrics()
                metrics.update({'screen/tokens_s':(stats.count['tokens']-initial)/max(time.monotonic()-start,1.),
                                'screen/worker_errors':sum(v not in (0,None) for v in status)})
                put(path/'metrics.json',metrics)
                wb.log(metrics)
                log('screened',len(done),len(rows));last=len(done)
            if any(v not in (0,None) for v in status):raise RuntimeError('screen worker failed, see worker logs')
            if finished:break
            time.sleep(20)
        if len(done)!=len(rows):raise RuntimeError('incomplete screening')
        atomic(path/'outcomes.jsonl',''.join(json.dumps(done[r['id']])+'\n' for r in rows))
        failure=False
    finally:
        for proc in children:
            if proc.poll() is None:proc.terminate()
        for proc in children:proc.wait()
        for fp in streams:fp.close()
        wb.finish(exit_code=int(failure))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=4)
    p.add_argument('--limit',type=int)
    p.add_argument('--gpus',help='comma-separated GPU IDs, used only with --run')
    p.add_argument('--run',action='store_true')
    p.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        cfg=config(args);rows=inputs(cfg)
        tag=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
        path=OUTPUT/f"screen-mix11b-{REV[:8]}-{len(rows)}x{args.samples}-{tag}"
        print(cfg,len(rows),path,flush=True)
        if args.run:
            if not args.gpus:p.error('choose GPUs explicitly')
            gpus=args.gpus.split(',')
            if len(set(gpus))!=len(gpus) or not all(g.isdigit() for g in gpus):p.error('invalid GPU list')
            path.mkdir(parents=True,exist_ok=True)
            with (path/'screen.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                run(path,cfg,rows,gpus)
