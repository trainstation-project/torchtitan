"""Tag repeated rejected predictions for review without changing the four-shot rule."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time
from audit_screen import INPUT, read, normalize_integer
from common import atomic, put, stamp
from screen_until import jsonl


def repeated(group):
    if len(group)!=4 or sum(a['reward'] for a in group)!=1:
        return None
    votes=[]
    for a in group:
        if a['reward']:
            continue
        pred=a['prediction']
        if a['finish']!='stop' or not pred or not pred.strip():
            return None
        try:
            number=normalize_integer(pred)
        except (ValueError,OverflowError):
            return None
        votes.append(str(number) if number is not None else pred.strip())
    return votes[0] if len(set(votes))==1 else None


def report(path, source):
    final=(path/'verified.json').is_file()
    groups=defaultdict(list)
    for f in path.glob('attempts-*.jsonl'):
        with f.open() as fp:
            for line in fp:
                if line.endswith('\n'):
                    import json
                    a=json.loads(line)
                    groups[a['index']].append(a)
    selected=None
    if final:
        selected={x['id'] for x in read(path/'selected.jsonl')}
    flags=[]
    hist=Counter()
    for i, group in sorted(groups.items()):
        if len(group)!=4:
            continue
        row=source[group[0]['problem_id']]
        if selected is not None and row['id'] not in selected:
            continue
        hist[sum(a['reward'] for a in group)]+=1
        vote=repeated(group)
        if vote is not None:
            flags.append(dict(index=i,id=row['id'],source=row['source'],question=row['question'],
                              reference=row['answer'],rejected_prediction=vote))
    name='review.jsonl' if final else 'review.partial.jsonl'
    atomic(path/name,jsonl(flags))
    put(path/'review_status.json',dict(utc=stamp(),final=final,file=name,flagged=len(flags),
        scope='selected' if final else 'all completed, including out of order',
        histogram=[hist[k] for k in range(5)]))
    return final


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    source={r['id']:r for r in read(INPUT)}
    while not report(args.path,source) and args.watch:
        if time.time()-(args.path/'metrics.json').stat().st_mtime>900:
            break
        time.sleep(60)
