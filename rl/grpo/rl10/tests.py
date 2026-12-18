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
        pp=self.d/'train.jsonl'
        pp.write_bytes(CANDIDATE.read_bytes())
        put(self.d/'pool.json',dict(model=MODEL,revision=REV,sha256=POOL_SHA,size=POOL_SIZE))
        packets.pool.cache_clear();packets.order.cache_clear()
        for key,val in [('RUN',self.d),('POOL',pp)]:
            mock=patch.object(packets,key,val)
            mock.start()
            self.addCleanup(mock.stop)
        self.addCleanup(packets.pool.cache_clear)
        self.addCleanup(packets.order.cache_clear)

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
                tie_word_embeddings=True,pad_token_id=3,eos_token_id=2,bos_token_id=2)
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
        self.assertEqual(len(packets.pool()),POOL_SIZE)
        self.assertEqual(len({problem(i)['id'] for i in range(POOL_SIZE)}),POOL_SIZE)
        packets.pool.cache_clear()
        (self.d/'train.jsonl').write_text('bad')
        with self.assertRaises(ValueError):packets.pool()

    def test_diagnostics(self):
        from diagnostics import enrich
        g=dict(version=1,lengths=[4,8,6],finish=['stop','stop','length'],rewards=[1,0,0])
        h=dict(version=2,lengths=[2,6,6],finish=['stop','length','length'],rewards=[1,0,0])
        m={'train/response_tokens':14,'time/total_s':30,'time/updates_s':10,
           'rollout/seconds':18,'tis/mean':1,'tis/ess_fraction':1}
        enrich(m,2,[dict(g,version=0),g,h],[g,h],{'local0':2,'remote0':4})
        self.assertEqual(m['signal/positive_only_groups'],1)
        self.assertEqual(m['signal/contrast_groups'],1)
        self.assertEqual(m['async/expired_mixed_fraction'],1/3)
        self.assertEqual(m['signal/positive_token_share'],6/14)
        self.assertEqual(m['async/age_mean'],.5)
        self.assertEqual(m['length/wrong_mean'],8)
        self.assertEqual(m['length/p90'],8)

    def test_screen(self):
        from screen_mix import Stats
        st=Stats(2)
        st.add(dict(source='one',rewards=[1,0],finish=['stop','length'],lengths=[3,18]))
        st.add(dict(source='two',rewards=[1,0],finish=['stop','stop'],lengths=[19,4]))
        m=st.metrics()
        self.assertEqual(m['screen/finished_accuracy'],2/3)
        self.assertEqual(m['screen/reward'],.5)
        self.assertEqual(m['screen/contrast_fraction'],.5)
        self.assertEqual(m['screen/mixed_fraction'],1)
        self.assertEqual(m['screen/cut_fraction'],.25)
        self.assertEqual(m['screen/progress'],1)
        self.assertEqual(m['source/two_cut'],0)

    def test_packet(self):
        f=self.d/'test.npz'
        ends=[(np.array([10,100257],np.int32),np.array([-.2,-.1],np.float32),'stop',1)]*(SIZE-1)
        cuts=[(np.full(CONTEXT-2,32,np.int32),np.full(CONTEXT-2,-1,np.float32),'length',0)]
        meta=pack(f,5,4,[1,2],ends+cuts)
        s=list(train_rows(f,meta,5,0))
        self.assertEqual(len(s),SIZE-1)
        self.assertGreater(s[0]['adv'],0)
        self.assertEqual(s[0]['seq'].tolist(),[1,2,10,100257])
        self.assertEqual(len(s[0]['behavior']),2)
        with self.assertRaises(ValueError): unpack(f,meta,6)
        with self.assertRaises(ValueError): unpack(f,meta,3)
        with self.assertRaises(ValueError): unpack(f,dict(meta,draw=6),5)
        with self.assertRaises(ValueError): pack(f,5,4,[1,2],ends)

    def test_round_robin(self):
        q=pipeline.Buffer(self.d,0)
        # Release one job's worth of capacity at a time with all workers idle.
        for i in range(2*len(ids())):
            q.committed=2*i
            q.next=q.committed+2*(len(ids())-1)
            q.pump(0)
            self.assertEqual(list(q.pending),[ids()[i%len(ids())]])
            q.pump(0)  # Full FIFO must not move the cursor.
            self.assertEqual(q.rr_next,(i+1)%len(ids()))
            q.pending.clear()

    def test_round_robin_busy_slot(self):
        q=pipeline.Buffer(self.d,0)
        q.next=2*(len(ids())-1)
        q.pump(0)
        q.committed+=2
        q.pump(1)
        self.assertEqual(list(q.pending),ids()[:2])
        # Only slot 2 is idle in the first three. Start at the last slot,
        # dispatch to it, wrap past both busy slots, then dispatch to slot 2.
        q.rr_next=len(ids())-1
        q.committed+=4
        q.pump(1)
        self.assertEqual(list(q.pending),[ids()[0],ids()[1],ids()[-1],ids()[2]])
        self.assertEqual(q.rr_next,3)
        self.assertEqual(q.next-q.committed,2*len(ids()))

    def test_fifo_restart(self):
        q=pipeline.Buffer(self.d,0)
        q.pump(0)
        self.assertEqual(q.next,40)
        def finish(slot):
            job=q.pending[slot][0]
            groups=[]
            for x in job['draws']:
                (self.d/f'{x}.npz').touch()
                groups.append(dict(draw=x,problem_id=problem(x)['id'],version=job['version'],
                    lengths=[3]*SIZE,rewards=[int(x>0)]+[0]*(SIZE-1),finish=['stop']*SIZE))
            put(self.d/f"{job['serial']}.result",dict(slot=slot,job=job,groups=groups,seconds=1))
        for slot in ids()[1:]: finish(slot)
        batch=[];seen=[]
        q.pump(0)
        self.assertFalse(q.consume(0,batch,seen))
        finish(ids()[0])
        def collect(k,selected,scanned):
            for _ in range(10):
                q.pump(k)
                if q.consume(k,selected,scanned): return
                for slot in reversed(q.pending): finish(slot)
            self.fail('FIFO failed to fill batch')
        collect(0,batch,seen)
        self.assertEqual([m['draw'] for m in batch],list(range(1,BATCH+1)))
        with patch.object(pipeline,'roll',lambda step:self.d):
            pipeline.commit(self.d,0,seen,batch,3)
            self.assertEqual(pipeline.cursor(1),BATCH+1)
            self.assertEqual(pipeline.cursor(0),0)
        q.pump(0)
        for slot in list(q.pending): finish(slot)
        nxt=[]; scanned=[]
        collect(1,nxt,scanned)
        self.assertEqual([m['draw'] for m in nxt],list(range(BATCH+1,2*BATCH+1)))
        self.assertTrue(any(x['version']==0 for x in nxt))
        # Advance two versions without consuming the already buffered tail.
        last=[]; expired=[]
        q.consume(3,last,expired)
        self.assertFalse(last)
        self.assertGreater(len(expired),0)
        self.assertFalse(packets.valid(dict(rewards=[1]*SIZE)))
        self.assertFalse(packets.valid(dict(rewards=[0]*SIZE)))

    def test_sampling_guard(self):
        def draw(valid):
            return dict(version=0,rewards=[int(valid)]+[0]*(SIZE-1))
        for n in (320,MAX_DRAWS,MAX_DRAWS+1):
            q=pipeline.Buffer(self.d,0)
            q.results={i:draw(i>=n-BATCH) for i in range(n)}
            selected=[]; seen=[]
            if n>MAX_DRAWS:
                with self.assertRaises(RuntimeError): q.consume(0,selected,seen)
            else:
                self.assertTrue(q.consume(0,selected,seen))
                self.assertEqual(len(selected),BATCH)
                self.assertEqual(len(seen),n)

    def test_three_hosts(self):
        import launch, recipe
        self.assertEqual((CONTEXT,SIZE,BATCH,len(ids())),(32768,8,64,20))
        self.assertEqual(len(set(ids())),20)
        t=time.time()
        def wait(role,host,ts=t):
            put(self.d/(role+'.waiting'),dict(host=host,name=NAME,role=role,time=ts))
        with patch.object(launch,'RUN',self.d):
            wait('remote','B')
            with self.assertRaises(RuntimeError): launch.supervisors('A')
            wait('extra','B')
            with self.assertRaises(ValueError): launch.supervisors('A')
            wait('extra','A')
            with self.assertRaises(ValueError): launch.supervisors('A')
            wait('extra','C',t-90)
            with self.assertRaises(RuntimeError): launch.supervisors('A')
            wait('extra','C')
            hosts=launch.supervisors('A')
            self.assertEqual(hosts,dict(local='A',remote='B',extra='C'))
        put(self.d/'start.json',dict(hosts=hosts,step=0))
        with patch.object(recipe,'active',return_value=self.d):
            for role,n in ROLES.items():
                put(self.d/(role+'.heartbeat'),dict(host=hosts[role],time=t,pids=list(range(n))))
            recipe.check_nodes(self.d)
            for host,ts,count in [('B',t,8),('C',t-150,8),('C',t,7)]:
                put(self.d/'extra.heartbeat',dict(host=host,time=ts,pids=list(range(count))))
                with self.assertRaises(RuntimeError): recipe.check_nodes(self.d)

    def test_supervisors(self):
        import node
        from unittest.mock import Mock
        from types import SimpleNamespace
        hosts=dict(local='A',remote='B',extra='C')
        d=self.d/'launch'
        d.mkdir()
        put(d/'start.json',dict(hosts=hosts,step=0))
        free='VRAM Total Used Memory (B): 40000\n'*8
        for role,n in ROLES.items():
            children=[Mock(pid=1000+i) for i in range(n)]
            for child in children: child.poll.return_value=None
            popen=Mock(side_effect=children)
            events=iter([d,d,None])
            with (patch.object(node,'RUN',self.d),
                  patch.object(node,'active',side_effect=lambda: next(events)),
                  patch.object(node,'time',SimpleNamespace(time=time.time,sleep=lambda _:None)),
                  patch.object(node.socket,'gethostname',return_value=hosts[role]),
                  patch.object(node.subprocess,'check_output',return_value=free),
                  patch.object(node.subprocess,'Popen',popen),
                  patch.object(node,'halt')):
                if role=='local': node.main(role)
                else:
                    with self.assertRaises(StopIteration): node.main(role)
            self.assertEqual(get(d/(role+'.heartbeat'))['pids'],list(range(1000,1000+n)))
            self.assertEqual([p.kwargs['env']['CUDA_VISIBLE_DEVICES'] for p in popen.call_args_list],
                             [str(i) for i in range(n)])
            self.assertEqual([p.args[0][-1] for p in popen.call_args_list],
                             [f'{role}{i}' for i in range(n)])

    def test_isolation(self):
        import common, recipe
        self.assertNotEqual(recipe.RUN,common.RUN)
        self.assertEqual((common.CONTEXT,common.SIZE),(65536,16))
        self.assertEqual((ARGS.max_len,ARGS.token_budget,ARGS.nograd_token_budget),(CONTEXT,)*3)

if __name__=='__main__': unittest.main(verbosity=2)
