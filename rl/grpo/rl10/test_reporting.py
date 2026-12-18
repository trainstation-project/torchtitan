"""Run the real local W&B writer without uploading synthetic data or reserving GPUs."""
from pathlib import Path
import os,sys,tempfile,subprocess
from unittest.mock import patch
os.environ.update(WANDB_MODE='offline',WANDB_SILENT='true',WANDB_DISABLE_GIT='true',WANDB_DISABLE_CODE='true',
                  CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='')
import screen_mix as sc
import coordinator as co
import diagnostics,workspace_view as views
from recipe import *
import wandb

def needed(view):
    return {field for section in views.axes(views.make(view)) for x,ys in section for field in [x,*ys]}

def check():
    # Use a local saved step to exercise the same telemetry call as a real job.
    path=next((G/'runs').glob('*-RL9-*'))/'rollouts/step-59'
    msg=get(path/'metrics.json'); msg.update({'train/lr':1e-6,'train/grad_clipped':0,'rl_step':60})
    batch=get(path/'batch.json')
    seen=list(map(json.loads,(path/'groups_all.jsonl').read_text().splitlines()))
    selected=[g for g in seen if g['draw'] in batch['draws']]
    diagnostics.enrich(msg,59,seen,selected,dict.fromkeys(ids(),1))
    required={k for k in needed('rl10') if not k.startswith('aime')}
    assert not required-set(msg),required-set(msg)
    co.CONFIG.update(verify_prepared())
    assert co.CONFIG['rollout_gpus']==20 and co.CONFIG['group_size']==8
    assert len([key for key in msg if key.startswith('dispatch/')])==20
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        with patch.object(co,'RUN',tmp),patch.object(co,'NAME','test-granite-offline'):
            wb=co.open_log()
            assert wb is not None and wb.offline
            co.metric(wb,msg)
            assert wb.summary['train/entropy']==msg['train/entropy']
            assert wb.summary['async/age_mean']==msg['async/age_mean']
            wb.finish()
        cfg=sc.config(type('Args',(),dict(samples=4,limit=8)))
        cfg['input_sha256']='mock-input'
        rows=[dict(id=str(i),source=source,question='Test',answer='1') for i,source in enumerate(
              sorted({row['source'] for row in sc.inputs(dict(cfg,limit=None))}))]
        out=tmp/'screen-test-local';out.mkdir()
        class SimulatedProcess:
            def __init__(self,cmd,env,**kwargs):
                rank=env['FILTER_RANK']
                tasks=get(out/f'todo-{rank}.json')
                with (out/f'part-{rank}.jsonl').open('a') as f:
                    for i,q in tasks:
                        row=dict(problem_id=q['id'],source=q['source'],answers=4,rewards=[1,0,0,1],
                            finish=['stop','length','stop','stop'],lengths=[3,8,5,7],run=out.name,pass_rate=.5)
                        f.write(json.dumps(row)+'\n')
            def poll(self):return 0
            def wait(self):return 0
        # No GPU worker is launched. Keep SDK subprocesses real.
        from types import SimpleNamespace
        with patch.object(sc,'subprocess',SimpleNamespace(Popen=SimulatedProcess,STDOUT=subprocess.STDOUT)),patch.object(sc,'digest',return_value=cfg['step0_sha256']):
            sc.run(out,cfg,rows,['0','1'])
            sc.run(out,cfg,rows,['0','1'])
        stats=get(out/'metrics.json')
        assert not needed('filter')-set(stats),needed('filter')-set(stats)
        assert stats['screen/finished_accuracy']==2/3 and stats['screen/reward']==.5
        assert len((out/'outcomes.jsonl').read_text().splitlines())==len(rows)
        print('W&B offline test passed. Training fields:',len(msg),'screen fields:',len(stats),'sources:',len(rows))
if __name__=='__main__':check()
