"""Offline, synthetic rollouts. No launcher, model, CUDA, optimizer or live writes."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import ast, tempfile,sys,statistics,random,hashlib
import numpy as np
from pathlib import Path
import json
folder=Path(__file__).resolve().parent
engine_dir=folder.parents[4]/'grpo'/'rl10'
print(engine_dir)
assert engine_dir.is_dir()
sys.path.insert(0,str(engine_dir))
import packets as pk
import pipeline as pp
import common as cm

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
trainer=ast.parse((cm.G/'trainer.py').read_text())
sc={'random':random,'statistics':statistics}
for name in ['plan_minibatches','group_advantages']:
 node=next(n for n in trainer.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'trainer.py','exec'),sc)

with tempfile.TemporaryDirectory(prefix='olmo-cpu-read-') as tmp:
 d=Path(tmp)
 pk.RUN=d
 pk.POOL=folder/'checked_keep.jsonl'
 info={'sha256':cm.digest(pk.POOL),'model':cm.MODEL,'revision':cm.REV,'size':7992}
 (d/'pool.json').write_text(json.dumps(info))
 assert info['sha256']==json.loads((folder/'preflight_report.json').read_text())['outputs']['checked_keep']
 assert len(pk.pool())==7992
 for e in (0,1):
  assert len({pk.problem(7992*e+i)['id'] for i in range(7992)})==7992
 pk.SIZE=pp.SIZE=8
 pk.BATCH=pp.BATCH=64
 pk.CONTEXT=pp.CONTEXT=32768
 pp.ids=lambda:[f'{role}{i}' for role,n in [('local',4),('remote',8),('extra',8)] for i in range(n)]
 b=pp.Buffer(d,0)
 batch=[];seen=[];first=True
 with redirect_stdout(StringIO()):
  while len(batch)<64:
   b.pump(0)
   if first:
    assert len(b.pending)==20 and b.next==40
    first=False
   if b.consume(0,batch,seen):break
   for slot,(job,start) in reversed(list(b.pending.items())):
    groups=[]
    for x in job['draws']:
     reward=[1,0,0,0,0,0,0,1] if x%3 else [0]*8
     answers=[]
     for i,r in enumerate(reward):
      n=32768-10 if i==4 else 9
      end='length' if i==4 else 'stop'
      ids=np.ones(n,dtype=np.int32)
      if end=='stop':ids[-1]=100257
      answers.append((ids,-np.ones(n,dtype=np.float32),end,r))
     groups.append(pk.pack(d/f'{x}.npz',x,0,[1]*10,answers))
    cm.put(d/f"{job['serial']}.result",dict(slot=slot,job=job,groups=groups,seconds=1))
 assert [g['draw'] for g in batch]==[i for i in range(96) if i%3!=0]
 samples=[]
 for i,g in enumerate(batch):
  ids,lp,p=pk.unpack(d/f"{g['draw']}.npz",g,0)
  adv=sc['group_advantages'](g['rewards'])
  assert len(adv)==8 and abs(sum(adv))<1e-6
  samples.extend(dict(group=i,seq=range(len(p)+n)) for n,f in zip(g['lengths'],g['finish']) if f=='stop')
 plan=sc['plan_minibatches'](samples,64,4,0)
 assert len(plan)==1 and sum(map(len,plan[0]))==448
 print('simulated, CPU only',len(b.slots),len(batch),len(batch)*8,len(samples),len(plan),[len(p) for p in plan[0]])
 print('loader sha256', info['sha256'])
