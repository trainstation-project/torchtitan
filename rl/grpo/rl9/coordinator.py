from common import *
from pipeline import Buffer,cursor,commit
from packets import pool
import signal, subprocess, sys, shutil
sys.path.insert(0,str(G))
import eval_wandb

CONFIG=dict(pool=str(POOL),size=3468,context=CONTEXT,group_size=SIZE,prompts=BATCH,
    max_age=1,tis_cap=2.,lr=1e-6,overlong='baseline',seed=0,init=str(INIT),eval_every=EVERY,
    save_every=SAVE,steps=TOTAL,trainer_gpus=4,rollout_gpus=12,fa_library='flash2',
    temperature=1.,top_p=1.,eval_context=131072)

def configure():
    pool()
    path=RUN/'config.json'
    if path.exists() and get(path)!=CONFIG: raise RuntimeError('config changed')
    put(path,CONFIG)
    if not (RUN/'eval/step-0').exists():
        baseline=next((G/'runs').glob('granite41-3b-RL8-*/eval/step-0'))
        shutil.copytree(baseline,RUN/'eval/step-0',ignore=shutil.ignore_patterns('LOGGED_TO_TRAIN_RUN'))
    verify_eval(0)

def verify_eval(step):
    for year in ('aime25','aime26'):
        s=get(RUN/'eval'/f'step-{step}'/year/'summary.json')
        if not s['complete'] or s['num_scored']!=150 or s['request_error_frac']!=0:
            raise ValueError(('invalid eval',step,year))

def open_log():
    try:
        key=Path('/root/.wandb_key')
        if not key.is_file(): return
        import wandb
        os.environ.update(WANDB_DISABLE_GIT='true',WANDB_DISABLE_CODE='true',WANDB_SILENT='true')
        os.environ['WANDB_API_KEY']=key.read_text().strip()
        wb=wandb.init(project='granite-math-rl',group=NAME,id=NAME,name=NAME,job_type='train',
            resume='allow',dir=str(RUN),config=CONFIG,settings=wandb.Settings(silent=True,init_timeout=40))
        wandb.define_metric('*',step_metric='rl_step')
        log('wandb',wb.url)
        return wb
    except Exception as e: log('local metrics only:',type(e).__name__)
    finally: os.environ.pop('WANDB_API_KEY',None)

def metric(wb,values=None):
    if wb is None: return
    try:
        if values is None: eval_wandb.log_pending(wb,str(RUN),log)
        else: wb.log(values)
    except Exception as e: log('metrics locally saved',type(e).__name__)

def evaluate(step):
    log('reference AIME at',step)
    env=dict(os.environ)
    for key in ('MAX_TOKENS','TAG','LIMIT','CUDA_VISIBLE_DEVICES','TEMPERATURE','TOP_P','NUM_SAMPLES'):
        env.pop(key,None)
    env.update(GPU='4,5,6,7',DP='4',MAX_MODEL_LEN='131072',PORT='8299',CONCURRENCY='44',
        PARALLEL_BENCH='1',KEEP_HF='1',NO_WANDB='1',BENCHMARKS='aime25,aime26')
    with (RUN/'logs/eval.log').open('a') as f:
        subprocess.run([str(ROOT/'sft/eval_ckpt.sh'),str(RUN),str(step)],env=env,stdout=f,
            stderr=subprocess.STDOUT,check=True)
    verify_eval(step)

def trainer(d,step):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='4',
             HF_HOME=str(ROOT/'hf'),HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1')
    with (RUN/'logs/trainer.log').open('a') as f:
        proc=subprocess.Popen([str(PY),'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
                     str(HERE/'train.py'),d.name,str(step)],env=env,stdout=f,stderr=subprocess.STDOUT,
                     start_new_session=True)
    log('trainer',proc.pid,'loading step',step)
    return proc

def wait_file(d,file,proc,seconds):
    start=time.monotonic()
    while not file.is_file():
        check_nodes(d)
        if proc.poll()!=None and not file.is_file(): raise RuntimeError(('trainer exited',proc.returncode))
        if time.monotonic()-start>seconds: raise TimeoutError(file)
        time.sleep(2)

def paused():
    return (RUN/'STOP').exists()

def main(d,step):
    if active()!=d: raise RuntimeError('controller not active')
    configure()
    q=Buffer(d,cursor(step))
    log('cursor',q.committed)
    wb=None
    proc=None
    try:
        if step and report(step): evaluate(step)
        wb=open_log()
        metric(wb)
        while step<TOTAL and not paused():
            if proc is None:
                proc=trainer(d,step)
                wait_file(d,d/f'trainer-{step}.ready',proc,800)
                log('trainer ready, all checks passed')
            start=time.monotonic()
            batch=[]; seen=[]
            while not paused():
                check_nodes(d)
                if proc.poll()!=None: raise RuntimeError('trainer stopped')
                q.pump(step)
                if q.consume(step,batch,seen): break
                if time.monotonic()-start>14400: raise TimeoutError('rollout')
                if len(seen): log_progress(d,step,seen,batch,q)
                time.sleep(3)
            if paused(): break
            log('sending update',step+1,'draws consumed',len(seen))
            stats=commit(d,step,seen,batch,time.monotonic()-start)
            # Fill free GPU slots with the current snapshot while training the next version.
            if step+1<TOTAL: q.pump(step)
            ready=d/f'trained-{step+1}'
            wait_file(d,ready,proc,3600)
            m=get(ready)['metrics']
            m.update({'rollout/'+key:val for key,val in stats.items()})
            m['rl_step']=step
            m['time/total_s']=time.monotonic()-start
            put(roll(step)/'metrics.json',m)
            metric(wb,m)
            step+=1
            log('step',step,'done',m)
            # Retain every eval snapshot, both recovery points and all in-flight versions.
            if step>=6:
                v=step-6
                if v and not report(v) and not (RUN/'state'/f'step-{v}').exists() and all(
                        job['version']>v for job,_ in q.pending.values()) and policy(v).is_dir():
                    shutil.rmtree(policy(v))
            if report(step):
                if proc.wait(timeout=300): raise RuntimeError('trainer failed')
                proc=None
                if not paused():
                    evaluate(step)
                    metric(wb)
        log('finishing at',step)
    finally:
        (d/'finish').touch()
        if proc and proc.poll() is None:
            try: proc.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=120)
        if wb is not None: wb.finish()

def log_progress(d,step,seen,batch,q):
    put(d/'progress.json',dict(step=step,consumed=len(seen),selected=len(batch),
            cursor=q.committed,dispatched=q.next,in_flight=len(q.pending),time=stamp()))
if __name__=='__main__':
    main(path_for(sys.argv[1]),int(sys.argv[2]))
