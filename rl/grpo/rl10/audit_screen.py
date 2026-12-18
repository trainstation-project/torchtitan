"""Cross-check the export against the original pool and all recorded four-way scores."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

from common import EVAL, MODEL, REV, RUN, digest, get, put, stamp
from screen_mix import INPUT

sys.path.insert(0, str(EVAL))
from benchmarks.aime import normalize_integer


def check(ok, message):
    if not ok:
        raise ValueError(message)


def correct(pred, gold):
    if pred is None:
        return 0
    p, g = normalize_integer(pred), normalize_integer(gold)
    return int((p == g) if p is not None and g is not None else pred.strip() == gold.strip())


def read(path):
    with path.open() as f:
        return list(map(json.loads, f))


def audit(path):
    cfg = get(path/'config.json')
    done = get(path/'DONE.json')
    check((cfg['model'], cfg['revision'], cfg['step0_sha256']) ==
          (MODEL, REV, get(RUN/'model.json')['step0_sha256']), 'checkpoint')
    check(cfg['input_sha256'] == digest(INPUT), 'pool changed')
    check((cfg['seed'],cfg['samples'],cfg['context']) == (42,4,65536), 'settings')
    for name, key in [('selected','sha256'),('outcomes','outcomes_sha256')]:
        check(digest(path/(name+'.jsonl')) == done[key], name+' hash')
    source = read(INPUT)
    check(len(source)==len({x['id'] for x in source})==75153, 'source IDs')
    random.Random(42).shuffle(source)
    attempts = {}
    for part in path.glob('attempts-*.jsonl'):
        for a in read(part):
            i,j = a['index'],a['slot']
            check(0<=i<len(source) and 0<=j<4 and a['seed']==9000000+16*i+j, 'seed')
            check(a['problem_id']==source[i]['id'] and (i,j) not in attempts, 'ID or duplicate')
            length = a['prompt_tokens']+a['length']
            check(a['prompt_tokens']>0 and a['length']>0 and length<=65536, 'token counts')
            check(a['finish']=='stop' or (a['finish']=='length' and length==65536 and
                  a['prediction'] is None), 'bad finish reason')
            check(correct(a['prediction'],source[i]['answer'])==a['reward'], 'score')
            attempts[i,j] = a
    outcomes = read(path/'outcomes.jsonl')
    check(len(attempts)==4*len(outcomes)==4*done['screened'], 'attempt count')
    hist = [0]*5
    expected = []
    contrast = 0
    prefix = 0
    for i,o in enumerate(outcomes):
        group = [attempts[i,j] for j in range(4)]
        check(o['index']==i and o['problem_id']==source[i]['id'] and o['answers']==4, 'order')
        for field, key in [('rewards','reward'),('finish','finish'),('lengths','length'),
                           ('predictions','prediction')]:
            check(o[field]==[a[key] for a in group], field)
        n = sum(o['rewards'])
        check(o['pass_rate']==n/4, 'rate')
        if cfg['target'] is None or len(expected)<cfg['target']:
            hist[n] += 1
            prefix += 1
            if 1<=n<=3:
                expected.append(source[i])
                contrast += n < o['finish'].count('stop')
    check(len(expected)==done['selected'], 'selected count')
    if cfg['target'] is None:
        check(len(outcomes)==len(source) or (path/'STOP').is_file(), 'unexpected cutoff')
    else:
        check(len(expected)==cfg['target'], 'target')
    check(hist==done['histogram'] and prefix==done['prefix'], 'cutoff')
    check(expected==read(path/'selected.jsonl'), 'selected questions, answers or order changed')
    check(len({x['question'] for x in expected})==len(expected), 'duplicate question text')
    report = dict(verified_utc=stamp(), selected=len(expected), histogram=hist, prefix=prefix,
        attempts=len(attempts), screened=len(outcomes), extra_groups=len(outcomes)-prefix,
        completed_correct_and_wrong=contrast, only_correct_and_truncated=len(expected)-contrast,
        sources=Counter(x['source'] for x in expected), sha256=done['sha256'])
    put(path/'verified.json', report)
    print(report, flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.wait:
        while not (args.path/'DONE.json').exists():
            if (args.path/'STOP').exists() or time.time()-(args.path/'metrics.json').stat().st_mtime>900:
                raise SystemExit('screen paused or stale')
            time.sleep(30)
    audit(args.path)
