import unittest, tempfile
from learning import *
import packets, pipeline
from packets import pack,unpack,train_rows,problem
from unittest.mock import patch
from transformers import GraniteConfig,GraniteForCausalLM

class Suite(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)

    def test_weights(self):
        o=torch.tensor([-1.,-1.,-2.],requires_grad=True)
        b=torch.tensor([-1.,-8.,-1.],requires_grad=True)
        w=weight(o,b)
        self.assertFalse(w.requires_grad)
        torch.testing.assert_close(w,torch.tensor([1.,2.,math.exp(-1)]))
        with self.assertRaises(ValueError): weight(o,b[:1])
        with self.assertRaises(ValueError): weight(o,b*float('nan'))

    def test_gradient(self):
        torch.manual_seed(5)
        cfg=GraniteConfig(vocab_size=97,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                logits_scaling=10.,embedding_multiplier=12.,attention_multiplier=1/64,residual_multiplier=.22,
                tie_word_embeddings=False,pad_token_id=3,eos_token_id=2,bos_token_id=2)
        m=GraniteForCausalLM(cfg).float()
        dev=torch.device('cpu')
        samples=[dict(seq=[2,13,8,4,7,2],adv=1.,n_prompt=2),dict(seq=[2,13,9,8,2],adv=-1.,n_prompt=2)]
        with patch.object(ARGS,'pad_id',3),patch.object(ARGS,'head_chunk',2):
            ref=T.old_logprobs(m,[[0,1]],samples,ARGS,dev)
            for i,s in enumerate(samples):
                s['behavior']=ref[i]+torch.linspace(-2,1,len(ref[i]))
            stats=gradients(m,samples,[0,1],ref,dev)
            self.assertEqual(stats[-1].item(),0.)
            gr=[p.grad.clone() for p in m.parameters()]
            m.zero_grad()
            for i,s in enumerate(samples):
                tok=torch.tensor([s['seq']])
                lp=m(tok).logits[0,1:-1].log_softmax(-1).gather(-1,tok[0,2:,None]).flatten()
                w=(ref[i]-s['behavior']).exp().clamp(max=2.)
                (-w*s['adv']*lp).sum().backward()
            for a,p in zip(gr,m.parameters()): torch.testing.assert_close(a,p.grad,rtol=1e-4,atol=2e-6)

    def test_data(self):
        self.assertEqual(len(packets.pool()),3468)
        self.assertEqual(len({problem(i)['id'] for i in range(3468)}),3468)
        self.assertTrue(all(.2<=r['guru_qwen3_30b_pass_rate']<=.8 for r in packets.pool()))
        self.assertNotEqual(problem(0)['id'],problem(3468)['id'])

    def test_packet(self):
        f=self.d/'test.npz'
        ends=[(np.array([10,100257],np.int32),np.array([-.2,-.1],np.float32),'stop',1)]*15
        cuts=[(np.full(CONTEXT-2,32,np.int32),np.full(CONTEXT-2,-1,np.float32),'length',0)]
        meta=pack(f,5,4,[1,2],ends+cuts)
        s=list(train_rows(f,meta,5,0))
        self.assertEqual(len(s),15)
        self.assertGreater(s[0]['adv'],0)
        self.assertEqual(s[0]['seq'].tolist(),[1,2,10,100257])
        self.assertEqual(len(s[0]['behavior']),2)
        with self.assertRaises(ValueError): unpack(f,meta,6)
        with self.assertRaises(ValueError): unpack(f,meta,3)
        with self.assertRaises(ValueError): unpack(f,dict(meta,draw=6),5)
        with self.assertRaises(ValueError): pack(f,5,4,[1,2],ends)

    def test_fifo_restart(self):
        q=pipeline.Buffer(self.d,0)
        q.pump(0)
        self.assertEqual(q.next,24)
        def finish(slot):
            job=q.pending[slot][0]
            groups=[]
            for x in job['draws']:
                (self.d/f'{x}.npz').touch()
                groups.append(dict(draw=x,problem_id=problem(x)['id'],version=job['version'],
                    lengths=[3]*16,rewards=[int(x>0)]+[0]*15,finish=['stop']*16))
            put(self.d/f"{job['serial']}.result",dict(slot=slot,job=job,groups=groups,seconds=1))
        for slot in ids()[1:]: finish(slot)
        batch=[];seen=[]
        q.pump(0)
        self.assertFalse(q.consume(0,batch,seen))
        finish(ids()[0]);q.pump(0)
        self.assertTrue(q.consume(0,batch,seen))
        self.assertEqual([m['draw'] for m in batch],list(range(1,17)))
        with patch.object(pipeline,'roll',lambda step:self.d):
            pipeline.commit(self.d,0,seen,batch,3)
            self.assertEqual(pipeline.cursor(1),17)
            self.assertEqual(pipeline.cursor(0),0)
        q.pump(0)
        for slot in list(q.pending): finish(slot)
        q.pump(1)
        nxt=[]; scanned=[]
        self.assertTrue(q.consume(1,nxt,scanned))
        self.assertEqual([m['draw'] for m in nxt],list(range(17,33)))
        last=[];expired=[]
        q.consume(2,last,expired)
        self.assertFalse(last)
        self.assertGreater(len(expired),0)
        self.assertFalse(packets.valid(dict(rewards=[1]*16)))
        self.assertFalse(packets.valid(dict(rewards=[0]*16)))

if __name__=='__main__': unittest.main(verbosity=2)
