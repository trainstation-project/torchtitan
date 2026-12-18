"""Audit the public datasets without touching any sampler, prompt pool or training code."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from compare import D, P, load, normalize_integer, src
from build import EVAL, read, sft_rows
from matching import Benchmarks, deduplicate
from prompt_format import RESIDUE, cleaned
from rules import detect, tokens

N = 13273
THINK = 'OLMo-Think'
ZERO = 'OLMo-Zero'
ACE = 'AceReason'
CASCADE = 'Cascade'
BAND = 'Think-1-5'
CONFIG = P/'filters/mix11b-19bad46b-seed42-x4-continuous'
ANSWERS = P/'filters/mix11b-19bad46b-seed42-x4-replay32k/live/outcomes.jsonl'
SUB = {'omega-combined-no-boxed': 'OMEGA', 'MathSub-30K': 'Klear',
       'rlvr_orz_math_57k_collected': 'ORZ', 'DAPO-Math-17k-Processed': 'DAPO',
       'AceReason-Math': 'AceReason'}


def save(name, data):
    dst = OUT/name
    if not dst.exists():
        with dst.open('x') as stream:
            stream.write(data)
    assert dst.read_text() == data, name


def save_csv(name, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save(name, stream.getvalue())


def integer(x):
    try:
        return None if x is None else normalize_integer(str(x))
    except (ValueError, OverflowError):
        return None


def fingerprint(q):
    return hashlib.sha256('\x1f'.join(tokens(q)).encode()).hexdigest()


def public_rows():
    cascade = json.loads((D/'casca-math.json').read_text())
    for ds in (THINK, ZERO, ACE, CASCADE):
        for j, (q, a, meta) in enumerate(src(ds)):
            tags = [ds]
            if ds == THINK:
                sub = SUB[meta['source'].split('/')[-1].removesuffix('_filtered')]
                tags.append('Think/'+sub)
                if meta['draws'] == 8 and 0 < meta['correct'] <= 5:
                    tags.extend([BAND, BAND+'/'+sub])
            if ds == CASCADE:
                assert cascade[j]['problem'] == q
                tags.append('Cascade/'+cascade[j]['source'])
            yield ds, j, q, integer(a), meta, tags


def extra_audit():
    # Exclude even review/reject overlaps, so prior exclusions cannot re-enter.
    old = {fingerprint(cleaned(x['question'])[0]) for x in load(P.parent/'math_candidates.jsonl')}
    refs = Benchmarks(read(EVAL))
    questions, flags, membership, origins = {}, {}, defaultdict(set), {}
    for ds, j, q, a, meta, tags in public_rows():
        if a is None:
            continue
        q = cleaned(q)[0]
        h = fingerprint(q)
        if h in old:
            continue
        k = h + '.' + str(a)
        membership[k].update(tags)
        if k in questions:
            continue
        origins[k] = (ds, j)
        questions[k] = dict(id=k, question=q, answer=str(a))
        check = detect(q)
        if not (30 <= len(q) <= 3000):
            check.flag('length', len(q))
        if RESIDUE.search(q):
            check.flag('format_conflict', True)
        refs.compare(q, tokens(q), check)
        flags[k] = check
    print('new unverified pairs', len(questions), flush=True)
    deduplicate(list(questions.values()), flags, sft_rows())
    rows, counts = [], defaultdict(Counter)
    for k, check in flags.items():
        ds, j = origins[k]
        for tag in membership[k] | {'union'}:
            counts[tag][check.status] += 1
            counts[tag]['total'] += 1
        rows.append(dict(id=k, first_source=ds, row_in_split=j, labels='|'.join(sorted(membership[k])),
                         status=check.status, flags='|'.join(check.reject+check.review)))
    save_csv('extra.csv', rows)
    save('extra.json', json.dumps(counts, sort_keys=True, indent=2)+'\n')
    print(json.dumps(counts, sort_keys=True))


if __name__ == '__main__':
    extra_audit()
