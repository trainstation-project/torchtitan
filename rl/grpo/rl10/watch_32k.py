"""Maintain 32K exports alongside a live 64K screen, without extra generation."""
import fcntl
import time
from common import get, log
from rescore_32k import load64, replay, PATH, ROOT


def main():
    out=ROOT/'live'
    out.mkdir(exist_ok=True,parents=True)
    with (out/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=0
        while True:
            m=get(PATH/'metrics.json')
            final=(PATH/'DONE.json').exists()
            if m['prefix']>last or final:
                old=load64(PATH)
                end=m['prefix'] if not final else get(PATH/'DONE.json')['prefix']
                if end>old.prefix:
                    raise RuntimeError('missing attempts')
                replay(old,end,out)
                last=end
            if final:
                log('complete',last)
                return
            if time.time()-(PATH/'metrics.json').stat().st_mtime>900:
                raise SystemExit('64K source stale')
            time.sleep(120)


if __name__=='__main__':
    main()
