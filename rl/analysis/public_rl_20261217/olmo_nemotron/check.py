"""Cross-check transfers independently using the prior matches and check near repeats against older IDs."""
import csv
import json
from collections import Counter, defaultdict

from inspect_sources import (ACE, BAND, CASCADE, OUT, P, THINK, ZERO, cleaned, fingerprint,
                             load, public_rows, save, save_csv)
from matching import deduplicate
from rules import detect


def verify():
    measured = {r['id']:r for r in csv.DictReader((OUT/'measured.csv').open())}
    groups = defaultdict(set)
    for r in csv.DictReader((OUT.parent/'matches.csv').open()):
        tag, q = r['source'], r['granite_id']
        if tag not in (THINK, ZERO, ACE, CASCADE):
            continue
        groups[tag].add(q)
        if tag==THINK:
            meta = json.loads(r['published_metadata'])
            bucket = 'incomplete' if meta['draws']!=8 else BAND if meta['correct'] else 'zero'
            groups[bucket].add(q)
    for tag in (THINK, ZERO, ACE, CASCADE, BAND):
        assert groups[tag] & measured.keys() == {q for q,r in measured.items() if tag in r['public_matches'].split('|')}
    groups['zero_only'] = groups['zero'] - groups[BAND]
    groups['missing_only'] = groups[THINK] - groups[BAND] - groups['zero']
    groups['non_overlap_ace'] = groups[ACE]-groups[BAND]-groups[CASCADE]
    checks = []
    for group, ids in sorted(groups.items()):
        rows = [measured[q] for q in ids & measured.keys()]
        totals = {c:sum(int(r[c]) for r in rows) for c in ('hits','cut','zero','pair','priority','gen64')}
        checks.append(dict(group=group, matched=len(ids), n=len(rows), **totals))
    save_csv('check.csv', checks)
    print(checks, flush=True)


def compare_older():
    # Insert prior statements first so a new item never displaces an old one.
    kept = {r['id']:r for r in csv.DictReader((OUT/'extra.csv').open()) if r['status']=='keep'}
    rows, flags = [], {}
    for r in load(P.parent/'math_candidates.jsonl'):
        r['question'] = cleaned(r['question'])[0]
        rows.append(r)
        flags[r['id']] = detect(r['question'])
    for ds,j,q,a,meta,tags in public_rows():
        if a is None:
            continue
        q = cleaned(q)[0]
        k = fingerprint(q)+'.'+str(a)
        if k in kept and k not in flags:
            rows.append(dict(id=k,question=q,answer=str(a)))
            flags[k] = detect(q)
    assert len(rows) == len(kept)+89645
    deduplicate(rows,flags,[])
    by_tag = defaultdict(Counter)
    other = []
    for k, row in kept.items():
        check = flags[k]
        for tag in ['union']+row['labels'].split('|'):
            by_tag[tag][check.status]+=1
        if check.status!='keep':
            other.append(dict(id=k,flags='|'.join(check.reject+check.review),other=json.dumps(check.evidence,sort_keys=True)))
    if other:
        save_csv('additional_flags.csv',other)
    save('extras_checked.json',json.dumps(by_tag,indent=2,sort_keys=True)+'\n')
    print(dict(by_tag))


if __name__ == '__main__':
    verify()
    compare_older()
