"""Export the subset with both a completed correct and a completed wrong response."""
import argparse
from collections import Counter
from pathlib import Path
from audit_screen import check, read
from common import atomic, digest, get, put, stamp
from screen_until import jsonl


def export(path):
    verified = get(path/'verified.json')
    done = get(path/'DONE.json')
    check(verified['sha256'] == done['sha256'] == digest(path/'selected.jsonl'), 'pool changed')
    check(done['outcomes_sha256'] == digest(path/'outcomes.jsonl'), 'scores changed')
    selected = read(path/'selected.jsonl')
    outcomes = read(path/'outcomes.jsonl')
    scores = {r['problem_id']: r for r in outcomes}
    contrast = []
    truncated = Counter()
    histogram = Counter()
    for row in selected:
        s = scores[row['id']]
        finished = {r for r,f in zip(s['rewards'],s['finish'],strict=True) if f == 'stop'}
        check(1 in finished and len(s['rewards'])==4, 'missing correct answer')
        truncated[s['finish'].count('length')] += 1
        if 0 in finished:
            contrast.append(row)
            histogram[sum(s['rewards'])] += 1
    check(len(contrast)==verified['completed_correct_and_wrong'], 'contrast count')
    target = path/'contrast.jsonl'
    atomic(target,jsonl(contrast))
    check(read(target)==contrast, 'export mismatch')
    put(path/'contrast_summary.json',dict(utc=stamp(),size=len(contrast),sha256=digest(target),
        source_sha256=verified['sha256'],selected_cut_histogram=truncated,
        contrast_correct_histogram=histogram,sources=Counter(x['source'] for x in contrast)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    export(parser.parse_args().path)
