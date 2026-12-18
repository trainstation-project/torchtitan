"""Run one local vLLM server per host and grade the merged AIME samples centrally."""
import asyncio
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.request import urlopen

from recipe import (RUN, NAME, ROLES, EVAL_CONTEXT, atomic, check_nodes, get, log,
                    path_for, policy, put)
from eval_switch import HARNESS, YEARS, request_dir

sys.path.insert(0, str(HARNESS))
from reasoning_eval import cli
from reasoning_eval.generate import generate

PORT = 8299
URL = f'http://127.0.0.1:{PORT}/v1'
SAMPLING = dict(temperature=1.0, top_p=0.95, max_tokens=None, presence_penalty=None,
                seed=0, extra_body=None)
N = 5
DEVICES = ','.join(map(str, range(8)))


def config(step, year):
    return dict(context_len=EVAL_CONTEXT, benchmark=year, model=f'{NAME}-step-{step}',
                api='chat', base_url=URL, sampling=SAMPLING, num_samples=N,
                num_problems=30, limit=None)


def subset(problems, role):
    if len(problems) != 30 or len({p.problem_id for p in problems}) != 30:
        raise ValueError('expected 30 unique AIME problems')
    return problems[list(ROLES).index(role)::len(ROLES)]


def read_rows(path, problems, *, complete=True, count=N, probe=False):
    """Accept only reference prompts and exactly the requested seeds per problem."""
    expected = {(p.problem_id, i): p.messages for p in problems for i in range(count)}
    rows = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith('\n') and not complete:
                    break  # a preemption may have left a partial final record
                r = json.loads(line)
                k = (r['problem_id'], r['sample_idx'])
                if (k in rows or k not in expected or r['seed'] != k[1]
                        or r['prompt'] != expected[k]):
                    raise ValueError(('bad AIME sample identity', path, k))
                if r['finish_reason'] == 'request_error' and not complete:
                    continue
                if (r['finish_reason'] not in ('length', 'stop')
                        or not 0 < r['prompt_tokens'] < EVAL_CONTEXT
                        or not 0 < r['completion_tokens'] <= EVAL_CONTEXT-r['prompt_tokens']
                        or (r['finish_reason']=='length' and not probe and
                            r['completion_tokens'] + r['prompt_tokens'] != EVAL_CONTEXT)):
                    raise ValueError(('invalid AIME response', path, k))
                rows[k] = r
    if complete and rows.keys() != expected.keys():
        raise ValueError(('missing AIME samples', path, len(rows), len(expected)))
    return list(rows.values())


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def wait_idle(timeout=150):
    deadline = time.monotonic()+timeout
    while True:
        mem=subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True,timeout=30)
        used=[int(x) for x in re.findall(r'Total Used Memory.*?: *(\d+)',mem)]
        if len(used)==8 and max(used)<8*2**30:
            return
        if time.monotonic()>deadline:
            raise RuntimeError(('expected eight free GPUs',used))
        time.sleep(3)


def server_args(step):
    return ['/usr/local/bin/vllm','serve',str(policy(step)), '--served-model-name',
            config(step,YEARS[0])['model'], '--tensor-parallel-size','1',
            '--data-parallel-size','8','--max-model-len',str(EVAL_CONTEXT),
            '--gpu-memory-utilization','0.90','--generation-config','vllm',
            '--enable-prefix-caching','--host','127.0.0.1','--port',str(PORT),
            '--reasoning-parser','deepseek_r1']


@contextmanager
def server(d, phase, step, role):
    wait_idle()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1',PORT))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=DEVICES)
    env.pop('VIRTUAL_ENV',None)
    with (phase/f'{role}.vllm.log').open('a') as f:
        # Stay in the slot's process group for supervisor cleanup if the node fails.
        proc = subprocess.Popen(server_args(step), env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+1200
            while True:
                check_nodes(d)
                if proc.poll() is not None:
                    raise RuntimeError(('evaluation server exited',role,proc.returncode))
                if time.monotonic()>deadline:
                    raise TimeoutError(('evaluation server startup',role))
                try:
                    with urlopen(URL+'/models',timeout=5) as response:
                        models=json.load(response)['data']
                except OSError:
                    time.sleep(3)
                    continue
                if not any(m['id']==config(step,YEARS[0])['model'] and
                           m['max_model_len']==EVAL_CONTEXT for m in models):
                    raise RuntimeError(('wrong AIME endpoint',role))
                break
            put(phase/(role+'.server'),dict(host=socket.gethostname(),step=step,
                                          devices=DEVICES,context=EVAL_CONTEXT,pid=proc.pid))
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
    wait_idle()


async def sample(year, problems, path, step, probe):
    count=N
    params=SAMPLING
    if probe:
        params=dict(SAMPLING,max_tokens=16)
        problems=problems[:4]
        count=2
    existing=read_rows(path, problems, complete=False, count=count,probe=probe)
    write_rows(path,existing)
    await generate(problems,out_path=path,base_url=URL,model=config(step,year)['model'],
                   api='chat',num_samples=count,sampling=params,concurrency=50,
                   request_timeout=8*3600)
    return len(read_rows(path,problems,count=count,probe=probe))


async def run_shard(phase, base, step, role, probe):
    tasks=[]
    for year in YEARS:
        problems=subset(cli.load_problems(year,None),role)
        tasks.append(sample(year,problems,base/'shards'/role/year/'samples.jsonl',step,probe))
    counts=await asyncio.gather(*tasks)
    put(phase/(role+'.counts'),dict(zip(YEARS,counts)))


def merge(base,step):
    sets={}
    for year in YEARS:
        problems=cli.load_problems(year,None)
        rows=[]
        for role in ROLES:
            rows.extend(read_rows(base/'shards'/role/year/'samples.jsonl',
                                  subset(problems,role)))
        if len(rows)!=150 or len({(r['problem_id'],r['sample_idx']) for r in rows})!=150:
            raise ValueError(('incomplete merged AIME evaluation',year))
        sets[year]=problems,rows
    for year,(problems,rows) in sets.items():
        out=base/year
        cli.check_config(out,config(step,year))
        write_rows(out/'samples.jsonl',rows)
        # Scores must reflect these exact records even after an interrupted merge.
        atomic(out/'scores.jsonl','')
        cli.score(problems,out,N,48)
        summary=cli.summarize(problems,out,N)
        if not summary['complete'] or summary['num_scored']!=150 or summary['request_error_frac']:
            raise RuntimeError(('invalid merged evaluation',year))
        log('merged',step,year,summary)


def main(tag, name, role):
    d=path_for(tag)
    check_nodes(d)
    req=get(d/'eval-request.json')
    step,probe=req['step'],req['probe']
    phase=request_dir(d,step,probe)
    if name!=phase.name or not (phase/'start').exists() or (phase/'resume').exists():
        raise RuntimeError('inactive evaluation')
    hosts=get(d/'start.json')['hosts']
    base=phase if probe else RUN/'eval'/f'step-{step}'
    if role=='merge':
        if probe or hosts['local']!=socket.gethostname():
            raise RuntimeError('unexpected merge')
        merge(base,step)
        return
    if hosts[role]!=socket.gethostname():
        raise RuntimeError('incorrect host')
    base.mkdir(parents=True,exist_ok=True)
    if not probe:
        for year in YEARS:
            cli.check_config(base/'shards'/role/year,config(step,year))
    os.environ['CUDA_VISIBLE_DEVICES']=DEVICES
    with server(d,phase,step,role):
        asyncio.run(run_shard(phase,base,step,role,probe))


if __name__=='__main__':
    main(*sys.argv[1:])
