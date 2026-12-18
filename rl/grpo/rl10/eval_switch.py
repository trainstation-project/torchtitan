"""RL10 control protocol. The three supervisors keep their existing worker PIDs."""
from recipe import (ROOT, HERE, RUN, ROLES, PY, TOTAL, active, check_nodes, get, ids,
                    log, os, policy, put, report, time)
import subprocess
import sys

HARNESS = ROOT/'torchtitan/eval/single-turn-reasoning'
CLIENT = HARNESS/'.venv/bin/python'
YEARS = ('aime25', 'aime26')


def request_dir(d, step, probe):
    if type(step) is not int or not 0 <= step <= TOTAL or (not probe and not report(step)):
        raise ValueError('invalid evaluation step')
    return d / (('probe-' if probe else 'eval-') + str(step))


def requested(d):
    path = d/'eval-request.json'
    if path.exists():
        req = get(path)
        root = request_dir(d, req['step'], req['probe'])
        if not (root/'resume').exists():
            return root
    return None


def wait_for(d, condition, timeout, description):
    deadline = time.monotonic() + timeout
    while not condition():
        check_nodes(d)
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(2)
    check_nodes(d)


def supervise_slot(d, slot):
    """A child owns the ROCm context. Its exit frees the card before eval starts."""
    if slot not in ids():
        raise ValueError(slot)
    role = slot[:-1]
    step, ticket = get(d/'start.json')['step'], 0
    resumed = None
    while active() == d:
        args = [sys.executable, '-Bu', str(HERE/'worker.py'), d.name, slot,
                str(step), str(ticket), resumed or '-']
        subprocess.run(args, check=True)
        if active() != d:
            return
        phase = requested(d)
        if phase is None:
            raise RuntimeError('sampler exited outside the evaluation barrier')
        ticket = get(phase/(slot+'.cursor'))['ticket']
        step = get(phase/'request.json')['step']
        put(phase/(slot+'.released'), dict(ticket=ticket))
        if slot == role+'0':
            wait_for(d, lambda: (phase/'start').exists(), 900, 'sampler release')
            subprocess.run([str(CLIENT), '-Bu', str(HERE/'eval_shard.py'), d.name,
                            phase.name, role], check=True, cwd=HARNESS)
            put(phase/(role+'.done'), dict(step=step))
        wait_for(d, lambda: (phase/'resume').exists(), 15000, 'evaluation completion')
        resumed = phase.name


def evaluate_distributed(d, step, queue, probe=False):
    """Drain in-flight draws without consuming or redispatching the FIFO."""
    check_nodes(d)
    base = RUN/'eval'/f'step-{step}'
    if not probe and (base/'wandb_metrics.json').exists():
        log('already evaluated', step)
        return
    if not (policy(step)/'model.safetensors').is_file():
        raise FileNotFoundError(policy(step))
    phase = request_dir(d, step, probe)
    phase.mkdir()
    log('three-node AIME', phase.name, 'draining', len(queue.pending), 'jobs')
    wait_for(d, lambda: all((d/f"{job['serial']}.result").exists()
                            for job,_ in queue.pending.values()), 7200, 'pending rollouts')
    req = dict(step=step, probe=probe)
    put(phase/'request.json', req)
    put(d/'eval-request.json', req)
    wait_for(d, lambda: all((phase/(s+'.released')).is_file() for s in ids()),
             600, 'GPU release')
    for s in ids():
        if get(phase/(s+'.released'))['ticket'] != queue.ticket[s]:
            raise RuntimeError(('sampler cursor mismatch', s))
    log('all rollout GPUs released', phase.name)
    (phase/'start').touch()
    wait_for(d, lambda: all((phase/(r+'.done')).is_file() for r in ROLES),
             14400, 'three-node AIME')
    if not probe:
        env = dict(os.environ, HF_HOME=str(ROOT/'hf'), HF_HUB_OFFLINE='1', NO_WANDB='1')
        with (RUN/'logs/eval.log').open('a') as f:
            subprocess.run([str(CLIENT), '-Bu', str(HERE/'eval_shard.py'),
                            d.name, phase.name, 'merge'], cwd=HARNESS, env=env,
                           stdout=f, stderr=subprocess.STDOUT, check=True)
            subprocess.run([str(PY), str(ROOT/'sft/log_eval_wandb.py'), str(base),
                            str(step), RUN.name], env=env, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
    log('three-node evaluation finished', phase.name, 'restoring rollout engines')
    (phase/'resume').touch()
    wait_for(d, lambda: all((phase/(s+'.restored')).is_file() for s in ids()),
             1200, 'sampler restore')
    for slot in ids():
        if get(d/(slot+'.ready'))['version'] != step:
            raise RuntimeError(('wrong restored sampler version',slot))
    log('rollout engines restored', step)
