"""Offline test with the staged pool, tokenizer and rollout code. No server or GPU calls."""
import os
os.environ.update(HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='',
                  TOKENIZERS_PARALLELISM='false')
from contextlib import redirect_stdout
from io import StringIO
import sys
from types import SimpleNamespace as Box
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from transformers import AutoTokenizer
from recipe import *
import packets, pipeline

def check(d):
    tok=AutoTokenizer.from_pretrained(str(INIT),local_files_only=True)
    starts=[]
    seeds=set()
    class Engine:
        def __init__(self,**kwargs):
            assert kwargs['max_model_len']==32768 and kwargs['max_num_seqs']==16
            assert kwargs['model']==str(INIT)
            starts.append(1)
            self.llm_engine=Box(engine_core=Box(shutdown=lambda:None))
        def get_tokenizer(self): return tok
        def generate(self,inputs,sampling_params,use_tqdm):
            assert len(inputs)==len(sampling_params)==2*SIZE
            out=[]
            for item,params in zip(inputs,sampling_params,strict=True):
                p=item['prompt_token_ids']
                x,j=divmod(params.seed-105000,SIZE)
                row=packets.problem(x)
                assert params.seed not in seeds and params.max_tokens==CONTEXT-len(p)
                seeds.add(params.seed)
                assert params.temperature==1. and params.top_p==1.
                assert tok.decode(p).count(r'\boxed{}')==1
                # First answer is right for two out of three prompts. One cut per group.
                if j==SIZE-1:
                    ids=np.full(params.max_tokens,20,np.int32)
                    end='length'
                else:
                    ans=int(row['answer'])+int(j!=0 or x%3==0)
                    ids=tok.encode('reasoning</think>\n'+r'\boxed{'+str(ans)+'}',add_special_tokens=False)+[100257]
                    end='stop'
                lp=Box(token_ids=ids,logprobs=np.full(len(ids),-1.,np.float32))
                result=Box(token_ids=ids,logprobs=lp,finish_reason=end)
                out.append(Box(outputs=[result],prompt_token_ids=p))
            return out

    with patch.dict(sys.modules,{'vllm':Box(LLM=Engine,SamplingParams=Box)}):
        import worker
    probe_answer=(np.array([100257]),np.array([-.5]),'stop',1)
    q=pipeline.Buffer(d,0)
    q.pump(0)
    assert len(q.pending)==20 and q.next==40
    put(d/'start.json',dict(step=0,hosts=dict(local='a',remote='b',extra='c')))
    # Run the first job from every slot in reverse order, using the real engine.generate.
    with patch.object(worker,'probe',return_value=([1],[probe_answer]*2)),redirect_stdout(StringIO()):
        for slot in reversed(ids()):
            with patch.object(worker,'active',side_effect=[d,None]):
                worker.serve(d,slot)
        q.pump(0)
    assert len(starts)==20 and len(seeds)==320
    batch=[]; seen=[]
    assert not q.consume(0,batch,seen)
    assert len(seen)==40 and [g['draw'] for g in batch]==[x for x in range(40) if x%3]
    for g in batch:
        assert g['rewards']==[1]+[0]*7 and g['finish']==['stop']*7+['length']
        _,_,p=packets.unpack(d/f"{g['draw']}.npz",g,0)
        assert len(p)+g['lengths'][-1]==CONTEXT
    print('Verified 20 slots, 40 prompts, 320 outputs, 40 cuts, FIFO order and exact context.')

if __name__=='__main__':
    with TemporaryDirectory() as directory:
        check(Path(directory))
