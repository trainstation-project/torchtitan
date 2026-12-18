"""Supervise this node's fixed set of GPU workers. No network service or executable jobs."""
from common import *
import sys, socket, signal, subprocess, re, fcntl

def halt(children):
    for p in children:
        if p.poll() is None:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
    for p in children:
        try: p.wait(timeout=25)
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()

def main(role):
    n=ROLES[role]
    lock=(HERE/(role+'.supervisor')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hostname=socket.gethostname()
    log('supervisor',role,hostname)
    while True:
        d=active()
        if d is None:
            if role=='local': return
            put(HERE/'remote.heartbeat',dict(host=hostname,time=time.time()))
            time.sleep(3)
            continue
        if (d/(role+'.error')).exists():
            time.sleep(3)
            continue
        children=[]
        try:
            start=get(d/'start.json')
            if (hostname==start['host'])!=(role=='local'): raise RuntimeError('role/host mismatch')
            mem=subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True)
            used=[int(x) for x in re.findall('Total Used Memory.*?: *(\\d+)',mem)]
            if len(used)!=8 or max(used)>8*2**30: raise RuntimeError(('GPUs busy or unexpected GPU count',used))
            log('starting',role,d)
            for i in range(n):
                slot=f'{role}{i}'
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='2',
                         HF_HOME=str(ROOT/'hf'),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
                with (d/f'{slot}.log').open('a') as f:
                    children.append(subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),d.name,slot],
                        env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL))
            while active()==d:
                put(d/(role+'.heartbeat'),dict(host=hostname,time=time.time(),pids=[p.pid for p in children]))
                for i,p in enumerate(children):
                    if p.poll()!=None: raise RuntimeError(f'{role}{i} exited {p.returncode}')
                time.sleep(3)
        except Exception as e:
            log('error',e)
            put(d/(role+'.error'),dict(reason=str(e)))
        finally:
            halt(children)
        if role=='local': return
        time.sleep(2)
if __name__=='__main__':
    def stop(*args): raise SystemExit()
    signal.signal(signal.SIGTERM,stop)
    main(sys.argv[1])
