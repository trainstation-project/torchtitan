"""Extend a verified screen in a separate directory until STOP or exhaustion."""
import argparse
import fcntl
import json
from common import HERE, REV, EVAL, stamp, get, put, digest, atomic, log
from screen_mix import OUTPUT, config, inputs
from screen_until import run, Results, consume, jsonl

BASE = OUTPUT / f'mix11b-{REV[:8]}-seed42-x4-mixed2000'
PATH = OUTPUT / f'mix11b-{REV[:8]}-seed42-x4-continuous'


def inherit(path, base, cfg, rows):
    old = get(base/'config.json')
    if dict(old, target=None) != cfg:
        raise ValueError('sampling configuration changed')
    done, audit = get(base/'DONE.json'), get(base/'verified.json')
    if digest(base/'selected.jsonl') != audit['sha256'] or audit['sha256'] != done['sha256']:
        raise ValueError('source pool changed')
    if digest(base/'outcomes.jsonl') != done['outcomes_sha256']:
        raise ValueError('source scores changed')
    results = Results(rows, None, base.name)
    parts = sorted(base.glob('attempts-*.jsonl'))
    for part in parts:
        with part.open('rb') as f:
            consume(f, results)
    if (results.prefix != done['screened'] or results.attempts != results.prefix*4 or
        jsonl(results.complete[i] for i in range(results.prefix)) != (base/'outcomes.jsonl').read_text() or
        jsonl(results.selected[:done['selected']]) != (base/'selected.jsonl').read_text()):
        raise ValueError('attempts do not reproduce verified source')
    if any(x.name != 'attempts-prior.jsonl' for x in path.glob('attempts-*.jsonl')):
        raise ValueError('destination already contains new attempts')
    prior = path/'attempts-prior.jsonl'
    atomic(prior, ''.join(x.read_text() for x in parts))
    info = dict(utc=stamp(), original=base.name, attempts=results.attempts, screened=results.prefix,
                selected=len(results.selected), contrast=len(results.contrast), sha256=digest(prior))
    put(path/'inherited.json', info)
    log('verified prior scores', info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus',required=True)
    gpus = p.parse_args().gpus.split(',')
    if len(gpus)!=len(set(gpus)) or not all(g.isdigit() for g in gpus):
        p.error('invalid GPU list')
    cfg = config(argparse.Namespace(samples=4,limit=None))
    cfg.update(target=None, concurrency=64, worker_sha256=digest(HERE/'screen_stream.py'),
               aime_sha256=digest(EVAL/'benchmarks/aime.py'), top_k=-1, order='shuffle-then-prefix')
    rows = inputs(cfg)
    PATH.mkdir(parents=True,exist_ok=True)
    with (PATH/'screen.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (PATH/'STOP').exists() and not (PATH/'DONE.json').exists():
            raise RuntimeError('stop marker present')
        if not (PATH/'inherited.json').exists():
            inherit(PATH, BASE, cfg, rows)
        if digest(PATH/'attempts-prior.jsonl')!=get(PATH/'inherited.json')['sha256']:
            raise ValueError('prior scores changed')
        run(PATH, cfg, rows, gpus, lock)
        from audit_screen import audit, read, INPUT
        from export_contrast import export
        from screen_review import report
        audit(PATH)
        export(PATH)
        report(PATH, {x['id']:x for x in read(INPUT)})
        log('finished and verified', PATH)


if __name__=='__main__':
    main()
