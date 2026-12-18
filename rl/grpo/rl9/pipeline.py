"""Bounded asynchronous FIFO. Sampling order and restart cursor are independent of completion time."""
from common import *
from packets import valid,problem,pool


def cursor(step):
    if step==0:return 0
    return get(roll(step-1)/'batch.json')['cursor']

class Buffer:
    def __init__(self,d,start):
        self.d=d
        self.next=start
        self.committed=start
        self.pending={}
        self.results={}
        self.serial=0
        self.ticket=dict.fromkeys(ids(),0)

    def pump(self,version):
        for slot,(job,started) in list(self.pending.items()):
            path=self.d/f"{job['serial']}.result"
            if not path.exists():
                if time.monotonic()-started>7200: raise TimeoutError((slot,job))
                continue
            r=get(path)
            if r['slot']!=slot or r['job']!=job: raise ValueError('mismatched job')
            for x,m in zip(job['draws'],r['groups'],strict=True):
                if (m['draw']!=x or m['problem_id']!=problem(x)['id'] or m['version']!=job['version']
                        or x in self.results or not (self.d/f'{x}.npz').is_file()):
                    raise ValueError('invalid result')
                self.results[x]=m
            del self.pending[slot]
            log(slot,'returned',job['draws'],'policy',job['version'],'seconds',round(r['seconds']))
        # At most one batch of two prompts per GPU ahead of the FIFO's read cursor.
        for slot in ids():
            if slot in self.pending or self.next-self.committed+2>2*len(ids()): continue
            ticket=self.ticket[slot]
            self.ticket[slot]+=1
            job=dict(ticket=ticket,serial=self.serial,version=version,draws=[self.next,self.next+1])
            self.serial+=1
            self.next+=2
            self.pending[slot]=(job,time.monotonic())
            put(self.d/f'{slot}-{ticket}.job',job)

    def consume(self,step,batch,seen):
        while self.committed in self.results and len(batch)<BATCH:
            g=self.results.pop(self.committed)
            self.committed+=1
            if step<g['version']: raise ValueError('future behavior policy')
            seen.append(g)
            if step-g['version']<=1 and valid(g): batch.append(g)
            if len(seen)>240: raise RuntimeError('insufficient mixed groups')
        return len(batch)==BATCH

def summarize(step,seen,batch,seconds):
    rewards=[sum(m['rewards']) for m in seen]
    total=SIZE*len(seen)
    cuts=sum(m['finish'].count('length') for m in seen)
    lengths=[n for m in seen for n in m['lengths']]
    used=sum(m['finish'].count('stop') for m in batch)
    return dict(reward=sum(rewards)/total,reward_mean=sum(rewards)/total,
        reward_mean_finished=sum(rewards)/max(1,total-cuts),
        reward_trained=sum(sum(m['rewards']) for m in batch)/used,
        groups_sampled=len(seen),groups_all_correct=rewards.count(SIZE),groups_all_wrong=rewards.count(0),
        groups_informative=sum(map(valid,seen)),groups_trained=len(batch),
        expired=sum(step-m['version']>1 for m in seen),
        age_one_groups=sum(step-m['version']==1 for m in batch),
        share_truncated=cuts/total,share_informative=sum(map(valid,seen))/len(seen),
        response_tokens_mean=sum(lengths)/total,tokens_generated=sum(lengths),
        pool_pass=(seen[-1]['draw']+1)/len(pool()),seconds=seconds)

def commit(d,step,seen,batch,seconds):
    r=roll(step)
    r.mkdir(exist_ok=True)
    stats=summarize(step,seen,batch,seconds)
    atomic(r/'groups_all.jsonl',''.join(json.dumps(m)+'\n' for m in seen))
    put(r/'meta.json',dict(step=step,wandb=stats))
    put(r/'batch.json',dict(step=step,cursor=seen[-1]['draw']+1,launch=d.name,
        draws=[m['draw'] for m in batch],versions=[m['version'] for m in batch]))
    put(d/f'train-{step}.json',batch)
    return stats
