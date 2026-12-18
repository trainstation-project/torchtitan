"""Granite G4 screen of normalized matches. Uses no training or GPU resources."""
import csv
import itertools
import json
from collections import Counter, defaultdict
from statistics import mean

from inspect_sources import (ACE, ANSWERS, BAND, CASCADE, CONFIG, N, P, THINK,
                             ZERO, fingerprint, integer, load, public_rows, save_csv)
from audit_screen import correct
from rescore_32k import load64, clip
from screen_review import repeated


def checked_screen():
    config = json.loads((CONFIG/'config.json').read_bytes())
    assert config['revision'].startswith('19bad46b') and config['temperature']==config['top_p']==1
    old = load64(CONFIG)
    assert old.prefix >= N
    data = {}
    for i, r in enumerate(itertools.islice(load(ANSWERS), N)):
        q = old.rows[i]
        assert i == r['index'] and q['id']==r['problem_id']
        original = [old.parts[i][j] for j in range(4)]
        a = [clip(b) for b in original]
        assert [v['length'] for v in a] == r['lengths']
        assert [v['finish'] for v in a] == r['finish']
        assert [v['prediction'] for v in a] == r['predictions']
        for v in a + original:
            assert correct(v['prediction'], q['answer']) == v['reward']
        assert sum(v['reward'] for v in a)==r['correct32']==sum(r['rewards'])
        assert sum(v['reward'] for v in original)==r['correct64']
        wrong = [v['prediction'] for v in a if not v['reward'] and v['finish']=='stop']
        assert len(wrong)==r['wrong_finished32']
        pair = bool(wrong and r['correct32'])
        strict = pair and any(integer(p) is not None for p in wrong) and repeated(a) is None
        data[q['id']] = dict(index=i, hits=r['correct32'], cut=r['finish'].count('length'),
                             mixed=int(0<r['correct32']<4), pair=int(pair), priority=int(strict),
                             zero=int(r['correct32']==0), full=int(r['correct32']==4),
                             hits64=r['correct64'], pair64=int(bool(r['correct64'] and r['wrong_finished64'])),
                             gen32=sum(r['lengths']), gen64=sum(v['length'] for v in original))
    assert len(data)==N and sum(x['pair'] for x in data.values())==1383
    assert sum(x['gen64'] for x in data.values())==1140448524
    return old.rows, data


def main():
    pool, data = checked_screen()
    index = {(fingerprint(r['question']),int(r['answer'])):r['id'] for r in pool}
    assert len(index)==len(pool)==75153
    groups, pairs, prompts = (defaultdict(set) for _ in range(3))
    original, ints = Counter(), Counter()
    values = defaultdict(list)
    for ds, j, q, a, meta, tags in public_rows():
        k = fingerprint(q), a
        pid = index.get(k)
        for t in tags:
            original[t] += 1
            prompts[t].add(q)
            if a is not None:
                ints[t] += 1
                pairs[t].add(k)
            if pid:
                groups[t].add(pid)
        if pid and BAND in tags:
            values[pid].append(int(meta['correct']))
    assert [len(groups[t]) for t in (THINK, ZERO, ACE, CASCADE, BAND)]==[5769,6970,15643,9799,3740]
    rows = [dict(group=t, rows=original[t], unique_prompts=len(prompts[t]),
                 integer_rows=ints[t], distinct_integer_pairs=len(pairs[t]), matched=len(groups[t]))
            for t in sorted(original)]
    save_csv('composition.csv', rows)
    cross = [dict(group_a=x, group_b=y, normalized_integer_pairs=len(pairs[x]&pairs[y]),
                  common_local_ids=len(groups[x]&groups[y]))
             for x,y in itertools.combinations((THINK, ZERO, ACE, CASCADE, BAND),2)]
    save_csv('overlap.csv',cross)
    groups['all'] = {q['id'] for q in pool}
    for row in pool:
        groups['local/'+row['source'].split('/')[0]].add(row['id'])
    for pid, v in values.items():
        groups['Think-avg-4+' if mean(v)>=4 else 'Think-avg-1-2' if mean(v)<=2 else 'Think-avg-(2,4)'].add(pid)
    groups['Cascade-only-vs-Ace'] = groups[CASCADE] - groups[ACE]
    groups['Ace-only-vs-Cascade'] = groups[ACE] - groups[CASCADE]
    groups['Ace-and-Cascade'] = groups[ACE] & groups[CASCADE]
    groups['Band-and-Cascade'] = groups[BAND] & groups[CASCADE]
    groups['Band-or-Cascade'] = groups[BAND] | groups[CASCADE]
    groups['Band-only-vs-Cascade'] = groups[BAND] - groups[CASCADE]
    groups['Cascade-only-vs-Band'] = groups[CASCADE] - groups[BAND]
    groups['Think-rest'] = groups[THINK] - groups[BAND]
    groups['RL9-clean'] = {r['id'] for r in load(P/'cpu_filter/v1/rl9_keep.jsonl')}
    assert groups['RL9-clean'] <= groups['all']
    stats = []
    for t in sorted(set(original) | set(groups)):
        ids = groups[t]
        for split, lo, hi in [('full',0,N),('later',10381,N)]:
            seen = [data[k] for k in ids if k in data and lo <= data[k]['index'] < hi]
            n = len(seen)
            z = Counter()
            for row in seen:
                z.update(row)
            def pc(d, b=n):
                return round(100*d/b,2) if b else ''
            stats.append(dict(group=t, split=split, local=len(ids), screened=n,
                              right_pct=pc(z['hits'],4*n), cut_pct=pc(z['cut'],4*n),
                              zero_pct=pc(z['zero']), all_right_pct=pc(z['full']), mixed=z['mixed'],
                              pair=z['pair'], pair_pct=pc(z['pair']), priority=z['priority'],
                              priority_pct=pc(z['priority']), pair64=z['pair64'], right64_pct=pc(z['hits64'],4*n),
                              generated64=z['gen64'], generated32=z['gen32'],
                              priority_per_100M64=round(z['priority']*1e8/z['gen64'],2) if n else '',
                              pair_per_100M64=round(z['pair']*1e8/z['gen64'],2) if n else ''))
    save_csv('results.csv',stats)
    records = []
    for pid, row in sorted(data.items(),key=lambda x:x[1]['index']):
        membership = '|'.join(t for t in sorted(original) if pid in groups[t])
        records.append(dict(id=pid, **row, olmo_correct_out_of_8='|'.join(map(str,values[pid])),
                            public_matches=membership))
    save_csv('measured.csv',records)
    for r in stats:
        if r['split']=='full' or r['group'] in [BAND,'all',CASCADE,'Think-avg-4+']:
            print(*(r[k] for k in ('group','split','local','screened','right_pct','cut_pct','zero_pct',
                                    'pair','pair_pct','priority','priority_pct','priority_per_100M64')))


if __name__=='__main__':
    main()
