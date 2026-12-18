from recipe import *
import socket, threading, subprocess, sys, fcntl, uuid, signal, argparse
def heartbeat(d,stop):
    while not stop.wait(5): (d/'heartbeat').touch()
def preflight(d,node):
    if (d/'END').exists(): raise InterruptedError('end of preflight')
    if node.poll() is not None: raise RuntimeError('local supervisor stopped')
    for role in ROLES:
        err=d/(role+'.error')
        if err.exists(): raise RuntimeError(get(err))
    if (RUN/'STOP').exists(): raise InterruptedError('STOP requested before training')

def supervisors(local):
    hosts={'local':local}
    for role in ROLES:
        if role=='local': continue
        path=RUN/(role+'.waiting')
        if not path.exists(): raise RuntimeError('missing waiting supervisor: '+role)
        beat=get(path)
        if (beat['role']!=role or beat['name']!=NAME or
                not -15<=time.time()-beat['time']<=60):
            raise RuntimeError('invalid or stale waiting supervisor: '+role)
        hosts[role]=beat['host']
    validate_hosts(hosts)
    return hosts

def check_assets():
    from packets import pool
    pool()
    verify_prepared()
    staged=get(RUN/'model.json')
    if (staged['revision']!=REV or staged['model']!=MODEL or
        digest(policy(0)/'model.safetensors')!=staged['step0_sha256']):
        raise RuntimeError('wrong model')
    last=RUN/'state/LATEST'
    step=int(last.read_text()) if last.exists() else 0
    if not 0<=step<TOTAL: raise RuntimeError('invalid or completed step')
    if not (policy(step)/'model.safetensors').is_file(): raise RuntimeError('missing published policy')
    if step:
        for f in (RUN/'state'/f'step-{step}'/'optimizer.pt',roll(step-1)/'batch.json'):
            if not f.is_file(): raise RuntimeError(('missing recovery file',f))
    return step

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true',help='Check prepared assets on CPU and exit without launching')
    modes.add_argument('--preflight',action='store_true',help='Start GPU probes and wait for approval before training')
    args=parser.parse_args()
    if args.check:
        log('offline checks passed',NAME,'step',check_assets(),'slots',len(ids()),'pool',POOL_SIZE)
        log('STOP', (RUN/'STOP').exists(), 'active',active())
        for role in ROLES:
            if role=='local': continue
            path=RUN/(role+'.waiting')
            if not path.exists():
                log(role,'no waiting heartbeat')
                continue
            beat=get(path)
            log(role,beat['host'],'waiting heartbeat age (s)',round(time.time()-beat['time'],1))
        return
    with (RUN/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start_run(args)

def start_run(args):
    if active() or (RUN/'STOP').exists(): raise RuntimeError('launch already active or paused')
    step=check_assets()
    hosts=supervisors(socket.gethostname())
    d=path_for(uuid.uuid4().hex[:12])
    d.mkdir()
    log('preflight',d)
    put(d/'start.json',dict(step=step,hosts=hosts))
    (d/'heartbeat').touch()
    stop=threading.Event()
    threading.Thread(target=heartbeat,args=(d,stop),daemon=True).start()
    atomic(RUN/'active',d.name)
    node=None
    try:
        node=subprocess.Popen([sys.executable,'-u',str(HERE/'node.py'),'local'])
        start=time.monotonic()
        while True:
            preflight(d,node)
            if all((d/(slot+'.ready')).exists() for slot in ids()): break
            if time.monotonic()-start>1000: raise TimeoutError('worker warmup')
            time.sleep(3)
        check_nodes(d)
        log('all',len(ids()),'workers ready',hosts)
        if args.preflight:
            while not (d/'approved').exists():
                preflight(d,node)
                if time.monotonic()-start>2700: raise TimeoutError('preflight')
                time.sleep(2)
        preflight(d,node)
        import driver
        driver.run(d,node,step)
    finally:
        stop.set()
        (d/'END').touch()
        if node is not None: node.wait(timeout=120)
if __name__=='__main__':
    def shutdown(*args): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,shutdown)
    main()
