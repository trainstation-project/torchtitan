"""Screen in seed-42 order to a fixed number of mixed groups, without starting RL."""
import argparse
import collections
import fcntl
import json
import os
import re
import socket
import subprocess
import time

from common import HERE, EVAL, CONTEXT, SIZE, REV, ROOT, digest, policy, put, get, atomic, log, stamp
from screen_mix import config, inputs, Stats, OUTPUT

def jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)


class Results:
    def __init__(self, rows, target, name):
        self.rows, self.target, self.name = rows, target, name
        self.parts = collections.defaultdict(dict)
        self.complete = {}
        self.prefix = 0
        self.selected = []
        self.contrast = []
        self.stats = Stats(len(rows))
        self.attempts = self.tokens = 0
        self.hist = [0]*5

    def add(self, a):
        i, j = a['index'], a['slot']
        if not 0 <= i < len(self.rows) or not 0 <= j < 4:
            raise ValueError('invalid attempt')
        row = self.rows[i]
        total = a['length'] + a['prompt_tokens']
        if (a['problem_id'] != row['id'] or j in self.parts[i] or
            a['seed'] != 9000000+i*SIZE+j or a['reward'] not in (0,1) or
            a['length'] <= 0 or total > CONTEXT or a['finish'] not in ('stop','length') or
            (a['finish']=='length' and (total != CONTEXT or a['reward']))):
            raise ValueError(('bad or duplicate result', i, j))
        self.parts[i][j] = a
        self.attempts += 1
        self.tokens += a['length']
        if len(self.parts[i]) != 4:
            return
        group = [self.parts[i][k] for k in range(4)]
        if len({x['prompt_tokens'] for x in group}) != 1:
            raise ValueError('prompt changed')
        rewards = [x['reward'] for x in group]
        data = dict(index=i, run=self.name, problem_id=row['id'], source=row['source'],
                    answers=4, rewards=rewards, pass_rate=sum(rewards)/4,
                    finish=[x['finish'] for x in group], lengths=[x['length'] for x in group],
                    predictions=[x['prediction'] for x in group])
        self.complete[i] = data
        while self.prefix in self.complete and (self.target is None or len(self.selected) < self.target):
            x = self.complete[self.prefix]
            self.stats.add(x)
            n = sum(x['rewards'])
            self.hist[n] += 1
            if 0 < n < 4:
                self.selected.append(self.rows[self.prefix])
                if n < x['finish'].count('stop'):
                    self.contrast.append(self.rows[self.prefix])
            self.prefix += 1

    def save(self, path, start, initial, issued):
        m = self.stats.metrics()
        m.update(utc=stamp(), target=self.target, issued=issued, attempts=self.attempts,
                 completed=len(self.complete), prefix=self.prefix, selected=len(self.selected),
                 histogram=self.hist, tokens_finished=self.tokens,
                 mixed_completed=sum(0 < x['pass_rate'] < 1 for x in self.complete.values()),
                 tokens_s=(self.tokens-initial)/max(1,time.monotonic()-start))
        atomic(path/'selected.partial.jsonl', jsonl(self.selected))
        if self.target is None:
            atomic(path/'contrast.partial.jsonl', jsonl(self.contrast))
            m.update(contrast=len(self.contrast), mode='until-stop')
        put(path/'metrics.json', m)
        with (path/'history.jsonl').open('a') as f:
            f.write(json.dumps(m)+'\n')
        log('issued', issued, 'answers', self.attempts, 'complete', len(self.complete),
            'prefix', self.prefix, 'hist', self.hist, 'selected', len(self.selected))

    def finish(self, path):
        if len(self.complete) != len(self.parts) or self.prefix < 1:
            raise RuntimeError('unfinished groups')
        if self.target is None:
            if self.prefix != len(self.complete):
                raise RuntimeError('gap in continuous run')
        elif len(self.selected) != self.target and self.prefix != len(self.rows):
            raise RuntimeError('early stop')
        atomic(path/'outcomes.jsonl', jsonl(self.complete[k] for k in sorted(self.complete)))
        atomic(path/'selected.jsonl', jsonl(self.selected))
        put(path/'DONE.json', dict(utc=stamp(), selected=len(self.selected), prefix=self.prefix,
            screened=len(self.complete), histogram=self.hist, target=self.target,
            sha256=digest(path/'selected.jsonl'), outcomes_sha256=digest(path/'outcomes.jsonl')))


def consume(f, results, repair=False):
    while True:
        pos = f.tell()
        line = f.readline()
        if not line.endswith(b'\n'):
            f.seek(pos)
            if line and repair:
                with open(f.name + f'.partial-{time.time_ns()}', 'wb') as backup:
                    backup.write(line)
                f.truncate()
            return
        results.add(json.loads(line))


def run(path, cfg, rows, gpus, lock):
    if (path/'config.json').exists() and get(path/'config.json') != cfg:
        raise ValueError('different configuration')
    if (path/'DONE.json').exists():
        log('already finished', get(path/'DONE.json'))
        return
    put(path/'config.json', cfg)
    results = Results(rows, cfg['target'], path.name)
    for part in sorted(path.glob('attempts-*.jsonl')):
        with part.open('rb+') as f:
            consume(f, results, True)
    pending = collections.deque(i for i in range(len(rows)) if i not in results.complete)
    if digest(policy(0)/'model.safetensors') != cfg['step0_sha256']:
        raise ValueError('Step 0 digest mismatch')
    mem = subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True)
    used = [int(x) for x in re.findall(r'Total Used Memory.*?: *(\d+)',mem)]
    if any(used[int(g)] > 8*2**30 for g in gpus):
        raise RuntimeError(('busy GPUs', used))
    log('verified model, launching on', socket.gethostname(), gpus)
    children, streams, assigned = [], [], []
    start, initial = time.monotonic(), results.tokens
    try:
        for rank, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2',
                       HF_HOME=str(ROOT/'hf'), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            env.pop('WANDB_API_KEY', None)
            f = (path/f'attempts-{rank}.jsonl').open('ab+')
            f.seek(0, 2)
            streams.append(f)
            assigned.append(set())
            with (path/f'worker-{rank}.log').open('a') as logf:
                children.append(subprocess.Popen(['/usr/bin/python3','-Bu',str(HERE/'screen_stream.py'),
                    str(path),str(rank)], stdin=subprocess.PIPE, stdout=logf, stderr=subprocess.STDOUT,
                    env=env, pass_fds=(lock.fileno(),)))
        put(path/'launch.json', dict(start=stamp(),host=socket.gethostname(),pid=os.getpid(),
                                    gpus=gpus,workers=[p.pid for p in children]))
        last = -100
        while True:
            status = [p.poll() for p in children]
            for f in streams:
                consume(f, results)
            if any(v not in (None,0) for v in status):
                raise RuntimeError(('worker failed', status))
            drain = (not pending or (cfg['target'] is not None and len(results.selected) >= cfg['target']) or (path/'STOP').exists())
            if not drain:
                for rank, proc in enumerate(children):
                    if proc.stdin.closed or status[rank] is not None:
                        raise RuntimeError('unexpected worker exit')
                    jobs = assigned[rank]
                    jobs.difference_update([i for i in jobs if i in results.complete])
                    busy = sum(4-len(results.parts[i]) for i in jobs)
                    while pending and busy <= cfg['concurrency']-4:
                        i = pending.popleft()
                        slots = [j for j in range(4) if j not in results.parts[i]]
                        proc.stdin.write((json.dumps([i,slots])+'\n').encode())
                        busy += len(slots)
                        jobs.add(i)
                    proc.stdin.flush()
            else:
                for p in children:
                    if not p.stdin.closed:
                        p.stdin.close()
            finished = all(v == 0 for v in status)
            if time.monotonic()-last >= 30 or finished:
                results.save(path,start,initial,len(rows)-len(pending))
                last = time.monotonic()
            if finished:
                break
            time.sleep(2)
        if len(results.complete) != len(rows)-len(pending):
            raise RuntimeError('missing results')
        if (path/'STOP').exists() and cfg['target'] is not None and len(results.selected) < cfg['target']:
            log('paused')
            return
        results.finish(path)
        log('finished', get(path/'DONE.json'))
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=int, default=2000)
    parser.add_argument('--gpus')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.target < 1:
        parser.error('positive target required')
    cfg = config(argparse.Namespace(samples=4, limit=None))
    cfg.update(target=args.target, concurrency=64, worker_sha256=digest(HERE/'screen_stream.py'),
               aime_sha256=digest(EVAL/'benchmarks/aime.py'), top_k=-1, order='shuffle-then-prefix')
    rows = inputs(cfg)
    path = OUTPUT/f'mix11b-{REV[:8]}-seed42-x4-mixed{args.target}'
    log(path, len(rows), cfg)
    if args.run:
        gpus = (args.gpus or '').split(',')
        if len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus):
            parser.error('choose GPUs explicitly')
        path.mkdir(parents=True,exist_ok=True)
        with (path/'screen.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(path,cfg,rows,gpus,lock)
