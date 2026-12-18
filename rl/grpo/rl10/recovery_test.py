"""Exercise the RL10 storage protocol and update path on CPU in an isolated temp dir."""
from learning import *
import tempfile
from unittest.mock import patch
import recipe,pipeline,packets,checkpoint
from transformers import GraniteConfig,GraniteForCausalLM

def check(tmp):
    torch.manual_seed(144)
    cfg=GraniteConfig(vocab_size=100352,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,logits_scaling=10.,
        embedding_multiplier=12.,attention_multiplier=1/64,residual_multiplier=.22,
        tie_word_embeddings=True,pad_token_id=100257,eos_token_id=100257,bos_token_id=100257)
    model=GraniteForCausalLM(cfg).float()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-6,betas=(.9,.98))
    device=torch.device('cpu',0)
    (tmp/'state').mkdir()
    (tmp/'rollouts').mkdir()
    (tmp/'assets').mkdir()
    cfg.to_json_file(str(tmp/'assets/config.json'))
    packet_file=tmp/'train.jsonl'
    packet_file.write_bytes(CANDIDATE.read_bytes())
    put(tmp/'pool.json',dict(size=POOL_SIZE,revision=REV,model=MODEL,sha256=POOL_SHA))
    for key in (*T.ASSET_FILES,'merges.txt','vocab.json'): (tmp/'assets'/key).touch()
    p=[100257,7]
    eos=100257
    truncated=(np.full(CONTEXT-len(p),30,np.int32),np.full(CONTEXT-len(p),-.2,np.float32),'length',0)
    examples=[dict(seq=p+[u,eos],n_prompt=2) for u in (17,30)]
    lp=T.old_logprobs(model,[[0,1]],examples,ARGS,device)
    assert not (tmp/'state/LATEST').exists()
    with patch.object(recipe,'RUN',tmp),patch.object(packets,'RUN',tmp),patch.object(packets,'POOL',packet_file),patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'max_memory_allocated',return_value=0):
        for k in range(2):
            groups=[]
            for draw in range(k*BATCH,(k+1)*BATCH):
                answers=[(np.asarray(s['seq'][2:],np.int32),lp[i].numpy(),'stop',1-i)
                         for i,s in enumerate(examples)]+[truncated]*(SIZE-2)
                groups.append(packets.pack(tmp/f'{draw}.npz',draw,0,p,answers))
            stats=pipeline.commit(tmp,k,groups,groups,2.)
            assert stats['age_one_groups']==BATCH*k
            batch=get(tmp/f'train-{k}.json')
            samples=[s for i,g in enumerate(batch) for s in packets.train_rows(tmp/f"{g['draw']}.npz",g,k,i)]
            assert len(samples)==2*BATCH
            metrics=update(model,optimizer,device,samples,k)
            assert metrics['train/response_tokens']==4*BATCH
            assert metrics['check/first_update_max_abs_log_ratio']==0.
            assert metrics['train/grad_norm']>0
            assert metrics['tis/ess_fraction']>.99
            assert T.latest_state(tmp)==(k or None)
            checkpoint.write_hf(model,str(tmp/'hf'/f'step-{k+1}'),str(tmp/'assets'),torch.bfloat16)
            checkpoint.save_state(model,optimizer,str(tmp),k+1,str(tmp/'assets'),2)
            n=T.latest_state(tmp)
            assert pipeline.cursor(n)==(k+1)*BATCH
            state=tmp/'state'/f'step-{n}'
            restored=GraniteForCausalLM.from_pretrained(str(state),local_files_only=True,dtype=torch.float32)
            assert restored.lm_head.weight is restored.model.embed_tokens.weight
            opt=torch.optim.AdamW(restored.parameters())
            opt.load_state_dict(torch.load(state/'optimizer.pt',map_location='cpu',weights_only=True))
            for a,b in zip(model.parameters(),restored.parameters(),strict=True):
                assert torch.equal(a,b)
                for key in ('step','exp_avg','exp_avg_sq'): assert torch.equal(optimizer.state[a][key],opt.state[b][key])
            log('restored',n,'cursor',pipeline.cursor(n),'grad norm',metrics['train/grad_norm'])
            model,optimizer=restored,opt
    log('checkpoint roundtrip passed')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d: check(Path(d))
