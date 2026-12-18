from common import *
import socket, threading, subprocess, sys, fcntl, uuid, signal, traceback
def heartbeat(d,stop):
    while not stop.wait(5): (d/'heartbeat').touch()
def preflight(d,node):
    if (d/'END').exists(): raise InterruptedError('end of preflight')
    if node.poll() is not None: raise RuntimeError('local supervisor stopped')
    for role in ROLES:
        err=d/(role+'.error')
        if err.exists(): raise RuntimeError(get(err))
    if (RUN/'STOP').exists(): raise InterruptedError('STOP requested before training')

def main():
    lock=(RUN/'driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active() or (RUN/'STOP').exists(): raise RuntimeError('launch already active or paused')
    remote=get(HERE/'remote.heartbeat')
    if time.time()-remote['time']>60 or remote['host']==socket.gethostname():
        raise RuntimeError('remote supervisor must be waiting on second pod')
    last=RUN/'state/LATEST'
    step=int(last.read_text()) if last.exists() else 0
    if not (policy(step)/'model.safetensors').is_file(): raise RuntimeError('missing published policy')
    d=path_for(uuid.uuid4().hex[:12])
    d.mkdir()
    log('preflight',d)
    put(d/'start.json',dict(step=step,host=socket.gethostname(),remote=remote['host']))
    (d/'heartbeat').touch()
    stop=threading.Event()
    threading.Thread(target=heartbeat,args=(d,stop),daemon=True).start()
    atomic(RUN/'active',d.name)
    node=subprocess.Popen([sys.executable,'-u',str(HERE/'node.py'),'local'])
    try:
        start=time.monotonic()
        while True:
            preflight(d,node)
            if all((d/(slot+'.ready')).exists() for slot in ids()): break
            if time.monotonic()-start>1000: raise TimeoutError('worker warmup')
            time.sleep(3)
        log('all 12 workers ready')
        if '--preflight' in sys.argv:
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
        node.wait(timeout=120)
if __name__=='__main__':
    def shutdown(*args): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,shutdown)
    main()
