"""Offline comparison of the pinned source, sampling snapshot and AIME prompts."""
from recipe import *
import ast,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',HF_HOME=str(ROOT/'hf'),
                  HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,str(ROOT/'torchtitan/eval/single-turn-reasoning'))
sys.path.insert(0,str(EVAL))
from reasoning_eval import benchmarks
from benchmarks.aime import MATH_INSTRUCTION
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch

def check():
    fn=next(n for n in ast.parse((HERE/'engine.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='prompt')
    scope=dict(MATH_INSTRUCTION=MATH_INSTRUCTION)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'engine.py','exec'),scope)
    tok,serv=[AutoTokenizer.from_pretrained(str(src),local_files_only=True) for src in (SOURCE,policy(0))]
    assert tok.pad_token_id==serv.pad_token_id==tok.eos_token_id==serv.eos_token_id==100257
    assert tok.chat_template==serv.chat_template and MATH_INSTRUCTION==benchmarks.MATH_INSTRUCTION
    n=0
    for year in (2025,2026):
        for p in benchmarks._load_matharena(f'MathArena/aime_{year}'):
            q=p.messages[0]['content'].removesuffix('\n'+MATH_INSTRUCTION)
            ids=scope['prompt'](tok,{'question':q})
            assert ids==serv.apply_chat_template(p.messages,add_generation_prompt=True,tokenize=True,return_dict=False)
            assert serv.decode(ids).endswith('<|im_start|>assistant\n<think>\n')
            n+=1
    assert n==60
    with POOL.open() as f:
        for i,row in enumerate(map(json.loads,f)):
            ids=scope['prompt'](serv,row)
            assert 0<len(ids)<CONTEXT and ids==scope['prompt'](tok,row)
    assert i+1==POOL_SIZE and digest(POOL)==POOL_SHA
    print('Verified',n,'AIME prompts and',i+1,'candidate prompts',flush=True)
    # One teacher-forced CPU forward on exactly the same native template.
    ids=scope['prompt'](serv,{'question':'What is 2+2?'})
    inp=torch.tensor([ids],dtype=torch.long)
    def forward(path):
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.float32,attn_implementation='eager')
        assert model.lm_head.weight is model.model.embed_tokens.weight
        assert sum(x.numel() for x in model.parameters())==get(RUN/'model.json')['parameters']
        with torch.inference_mode():
            logits=model.eval()(inp,use_cache=False,logits_to_keep=1).logits.detach().float()
            assert torch.isfinite(logits).all()
        return logits
    a,b=forward(SOURCE),forward(policy(0))
    assert torch.equal(a,b),(a-b).abs().max()
    print('Shared head and native tokenizer verified. Maximum logit difference',float((a-b).abs().max()))

if __name__=='__main__':check()
