from common import *
from packets import problem,pack,pool
from engine import make,probe,generate,reload
import sys

def serve(d,slot):
    pool()
    v=get(d/'start.json')['step']
    llm=make(policy(v))
    try:
        p,a=probe(llm,policy(v))
        if v==0 and (len(a[1][0])<1 or a[1][2]!='stop' or a[1][3]!=1):
            log('diagnostic 2+2 sample',a[1][2],a[1][3])
        put(d/(slot+'.ready'),dict(version=v,prompt=p,ids=a[0][0].tolist(),lp=a[0][1].tolist()))
        ticket=0
        while active()==d:
            inbox=d/f'{slot}-{ticket}.job'
            if not inbox.exists():
                time.sleep(1)
                continue
            job=get(inbox)
            if job['ticket']!=ticket: raise ValueError('bad ticket')
            ticket+=1
            serial=job['serial']
            new=job['version']
            if new<v or len(job['draws']) not in (1,2): raise ValueError('bad job')
            if new!=v:
                reload(llm,policy(new))
                v=new
                log('installed policy',v)
            draws=job['draws']
            started=time.time()
            log('sampling',draws,'version',v)
            put(d/(slot+'.busy'),dict(job=job,started=started))
            results=[]
            for draw,(p,a) in zip(draws,generate(llm,[problem(x) for x in draws],
                                      [x*SIZE+105000 for x in draws]),strict=True):
                summary=pack(d/f'{draw}.npz',draw,v,p,a)
                results.append(summary)
                log('finished',draw,sum(summary['rewards']),sum(summary['lengths']))
            put(d/f'{serial}.result',dict(slot=slot,job=job,groups=results,seconds=time.time()-started))
    finally:
        llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':
    serve(path_for(sys.argv[1]),sys.argv[2])
