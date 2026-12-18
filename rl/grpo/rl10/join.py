"""Start only a CPU waiting supervisor on one of the two RL10 sampler pods."""
from recipe import *
import argparse
import importlib.metadata
import socket
import subprocess
import sys

HOSTS={
    'shuo-dev-7cc9f74455-jcjt6':'remote',
    'shuo-dev-extra-855c748b5d-9pq7k':'extra',
}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('role',nargs='?',choices=['remote','extra'],help='role for a replacement pod')
    ap.add_argument('--check',action='store_true',help='check eligibility only, never start a process')
    args=ap.parse_args()
    host=socket.gethostname()
    role=args.role or HOSTS.get(host)
    if host=='shuo-dev-7cc9f74455-tgfbt' or not role or role!=HOSTS.get(host,role):
        raise SystemExit('Run on a sampler pod. For a replacement pod specify remote or extra.')
    if active(): raise SystemExit('RL10 already active')
    verify_prepared()
    if digest(POOL)!=POOL_SHA: raise ValueError('incorrect pool')
    log('sampler',host,role,'vllm',importlib.metadata.version('vllm'))
    if args.check: return
    path=RUN/(role+'.waiting')
    if path.exists():
        old=get(path)
        if time.time()-old['time']<15:
            if old['host']!=host: raise RuntimeError(('already registered',role,old['host']))
            log('already waiting',old)
            return
    logfile=RUN/'logs'/f'{role}-standby.log'
    with logfile.open('a') as f:
        proc=subprocess.Popen([sys.executable,'-Bu',str(HERE/'node.py'),role],
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(50):
        if proc.poll() is not None: raise RuntimeError(('supervisor failed',logfile))
        if path.exists():
            beat=get(path)
            if (beat.get('pid')==proc.pid and beat['host']==host and
                    beat['role']==role and time.time()-beat['time']<10):
                log('CPU standby registered',beat)
                return
        time.sleep(.2)
    raise TimeoutError(('missing supervisor heartbeat',logfile))

if __name__=='__main__': main()
