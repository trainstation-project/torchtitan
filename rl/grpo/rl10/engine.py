"""One persistent vLLM engine per GPU. Reload only between complete batches."""
from common import *
import sys, numpy as np
sys.path.insert(0,str(EVAL))
from benchmarks.aime import MATH_INSTRUCTION, is_correct
from vllm import LLM, SamplingParams

def prompt(tok, row):
    return tok.apply_chat_template([{'role':'user','content':row['question']+'\n'+MATH_INSTRUCTION}],
                                   add_generation_prompt=True,tokenize=True,return_dict=False)
def make(path):
    return LLM(model=str(path),dtype='bfloat16',max_model_len=CONTEXT,
               generation_config='vllm',gpu_memory_utilization=.84,
               max_num_seqs=32,enable_prefix_caching=False,seed=0,
               disable_log_stats=True,worker_extension_cls='validation_rpc.WeightsCheck')
def verify(llm,path):
    from safetensors import safe_open
    with safe_open(str(path/'model.safetensors'),framework='pt',device='cpu') as sf:
        expected=sf.get_slice('model.embed_tokens.weight')[:64,:].float().numpy().tobytes()
    if llm.collective_rpc('rl10_head_digest')!=[hashlib.sha256(expected).hexdigest()]:
        raise ValueError('bad published lm head')

def reload(llm,path):
    llm.collective_rpc('reload_weights',kwargs={'weights_path':str(path)},timeout=360)
    verify(llm,path)

def generate(llm,rows,seeds,size=SIZE,limit=CONTEXT):
    tok=llm.get_tokenizer()
    prompts=[list(prompt(tok,r)) for r in rows]
    inputs=[]; params=[]
    for p,seed in zip(prompts,seeds,strict=True):
        for i in range(size):
            inputs.append(dict(prompt_token_ids=p))
            params.append(SamplingParams(seed=seed+i,temperature=1.,top_p=1.,top_k=-1,
                logprobs=0,flat_logprobs=True,detokenize=False,max_tokens=limit-len(p)))
    out=llm.generate(inputs,sampling_params=params,use_tqdm=False)
    if len(out)!=len(inputs): raise ValueError('incomplete batch')
    for j,(p,row) in enumerate(zip(prompts,rows)):
        answers=[]
        for o in out[j*size:(j+1)*size]:
            x=o.outputs[0]
            ids=np.asarray(x.token_ids,dtype=np.int32)
            if list(o.prompt_token_ids)!=p or not ids.size or len(ids)+len(p)>limit:
                raise ValueError('prompt mismatch or invalid length')
            if hasattr(x.logprobs,'token_ids'):
                if not np.array_equal(x.logprobs.token_ids,ids): raise ValueError('misaligned logprobs')
                lp=np.asarray(x.logprobs.logprobs,dtype=np.float32)
            else:
                lp=np.asarray([t[int(a)].logprob for a,t in zip(ids,x.logprobs,strict=True)],dtype=np.float32)
            if lp.shape!=ids.shape or not np.isfinite(lp).all() or (lp>1e-4).any():
                raise ValueError('invalid logprobs')
            if x.finish_reason=='stop':
                if ids[-1]!=100257: raise ValueError('missing sampled EOS')
                text=tok.decode(ids.tolist(),skip_special_tokens=True)
                body=text.split('<think>',1)[-1].partition('</think>')[2]
                try: reward=int(is_correct(body,row['answer'])[0])
                except (ValueError,OverflowError): reward=0
            elif x.finish_reason=='length' and len(p)+len(ids)==limit:
                reward=0
            else: raise ValueError(('bad finish',x.finish_reason,len(p),len(ids),limit))
            answers.append((ids,lp,x.finish_reason,reward))
        yield p,answers

def probe(llm, path):
    row=dict(question='What is 2+2?',answer='4')
    def run():
        p,a=next(generate(llm,[row],[671],size=2,limit=192))
        return p,a
    before=llm.collective_rpc('rl10_model_digest')
    p,a=run()
    log('probe',len(p),[(len(ids),len(lp),f,ids[-1]) for ids,lp,f,r in a])
    reload(llm,path)
    q,b=run()
    if before!=llm.collective_rpc('rl10_model_digest') or p!=q:
        raise ValueError('reload modified parameters or prompt')
    for (x,y,_,_),(u,v,_,_) in zip(a,b,strict=True):
        n=min(len(x),len(u))
        change=np.flatnonzero(x[:n]!=u[:n])
        prefix=int(change[0]) if len(change) else n
        diff=float(np.abs(y[:prefix]-v[:prefix]).mean()) if prefix else float("inf")
        log('reload probe shared prefix',prefix,'mean logprob difference',diff)
        if prefix<min(8,n) or diff>.05: raise ValueError('unstable token distribution')
    log('all parameters bit-identical after reload',before)
    return q,b

if __name__=='__main__':
    path=RUN/'hf/step-0'
    llm=make(path)
    try:
        p,a=probe(llm,path)
        put(HERE/'probe.json',dict(prompt=p,ids=a[0][0].tolist(),lp=a[0][1].tolist()))
    finally:
        llm.llm_engine.engine_core.shutdown()
