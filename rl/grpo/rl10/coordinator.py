from recipe import *
from pipeline import Buffer,cursor,commit
from packets import pool
import signal, subprocess, sys, shutil
sys.path.insert(0,str(G))
import eval_wandb
from diagnostics import enrich
from eval_switch import evaluate_distributed

CONFIG={}

def configure():
    pool()
    CONFIG.update(verify_prepared())
    path=RUN/'config.json'
    if path.exists() and get(path)!=CONFIG: raise RuntimeError('config changed')
    put(path,CONFIG)
    # AIME must be measured on this model, never copied from an MB3 experiment.
    if not (RUN/'eval/step-0/wandb_metrics.json').is_file():
        evaluate(0)
    verify_eval(0)

def verify_eval(step):
    for year in ('aime25','aime26'):
        s=get(RUN/'eval'/f'step-{step}'/year/'summary.json')
        if not s['complete'] or s['num_scored']!=150 or s['request_error_frac']!=0:
            raise ValueError(('invalid eval',step,year))

def open_log():
    try:
        key=Path('/root/.wandb_key')
        if not key.is_file() and not os.getenv('WANDB_API_KEY') and os.getenv('WANDB_MODE')!='offline':
            log('No W&B credentials, writing local metrics only'); return
        import wandb
        os.environ.update(WANDB_DISABLE_GIT='true',WANDB_DISABLE_CODE='true',WANDB_SILENT='true')
        if key.is_file():os.environ.setdefault('WANDB_API_KEY',key.read_text().strip())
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
    env.update(GPU=TRAIN_DEVICES,DP=str(len(TRAIN_GPUS)),MAX_MODEL_LEN=str(EVAL_CONTEXT),PORT='8299',CONCURRENCY='44',
        PARALLEL_BENCH='1',KEEP_HF='1',NO_WANDB='1',BENCHMARKS='aime25,aime26')
    with (RUN/'logs/eval.log').open('a') as f:
        subprocess.run([str(ROOT/'sft/eval_ckpt.sh'),str(RUN),str(step)],env=env,stdout=f,
            stderr=subprocess.STDOUT,check=True)
    verify_eval(step)

def trainer(d,step):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=TRAIN_DEVICES,OMP_NUM_THREADS='4',
             HF_HOME=str(ROOT/'hf'),HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1')
    with (RUN/'logs/trainer.log').open('a') as f:
        proc=subprocess.Popen([str(PY),'-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(TRAIN_GPUS)}',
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
    check_nodes(d)
    configure()
    q=Buffer(d,cursor(step))
    log('cursor',q.committed)
    wb=None
    proc=None
    try:
        if os.getenv('RL10_EVAL_PROBE')=='1':
            evaluate_distributed(d,step,q,probe=True)
        if step and report(step):
            evaluate_distributed(d,step,q)
            verify_eval(step)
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
            m['rl_step']=step+1
            m['time/total_s']=time.monotonic()-start
            enrich(m,step,seen,batch,q.ticket)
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
                    evaluate_distributed(d,step,q)
                    verify_eval(step)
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
