from common import *
import sys
sys.path.insert(0,str(G))
import trainer, torch
src=G.parent/'math_rl_set_guru_30b_0_08.jsonl'
chosen=[r for r in map(json.loads,src.open()) if .2<=r['guru_qwen3_30b_pass_rate']<=.8]
assert len(chosen)==len({r['id'] for r in chosen})==3468
content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen)
if POOL.exists() and POOL.read_text()!=content:
    raise RuntimeError('pool changed')
atomic(POOL,content)
put(POOL.with_suffix('.stats.json'),dict(parent=digest(src),sha256=digest(POOL),n=len(chosen),field='guru_qwen3_30b_pass_rate',bounds=[.2,.8]))
log('pool',len(chosen),digest(POOL))
for d in ('state','rollouts','logs','hf','eval','launches'):
    (RUN/d).mkdir(parents=True,exist_ok=True)
if not (RUN/'hf/step-0/model.safetensors').exists():
    torch.set_num_threads(8)
    class Model:
        def state_dict(self):
            return trainer.load_file(str(INIT/'model.safetensors'))
    trainer.write_hf(Model(),str(RUN/'hf/step-0'),str(INIT),torch.bfloat16)
log('ready',RUN)
