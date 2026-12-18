"""Offline CPU import of the pinned official DAPO-Math-17k release. No changes to any run."""
import json
import re
import sys
import tempfile
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CPU = HERE.parent / 'cpu_filter'
sys.path[:0] = [str(CPU), str(HERE.parents[1])]
from build import read, dump, digest, sft_rows, EVAL, SFT
from common import norm_key
from matching import Benchmarks, deduplicate
from prompt_format import INSTRUCTION, RESIDUE, cleaned, messages
from rules import detect, tokens

REVISION = '65877096c24ffa7abc4e4fa5edb95cf3413a5674'
URL = 'https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/'+REVISION+'/data/dapo-math-17k.parquet'
SHA = '534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941'
FILE = HERE / 'dapo-math-17k.parquet'
PREFIX = ('Solve the following math problem step by step. The last line of your response should be of the form '
          'Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n')
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def load():
    if digest(FILE) != SHA:
        raise ValueError('Wrong release')
    by_id = {}
    copies = Counter()
    for b in pq.ParquetFile(FILE).iter_batches(batch_size=16384, use_threads=False):
        prompts = b.column(1)
        assert pc.all(pc.equal(pc.list_value_length(prompts), 1)).as_py()
        user = pc.list_flatten(prompts)
        assert pc.unique(user.field('role')).to_pylist() == ['user']
        cols = user.field('content'), b.column(3).field('ground_truth'), b.column(4).field('index')
        for q, a, uid in zip(*(c.to_pylist() for c in cols), strict=True):
            if uid not in by_id:
                assert q.startswith(PREFIX) and q.endswith(SUFFIX) and re.fullmatch(r'-?[0-9]+', a)
                by_id[uid] = (q, a)
            elif by_id[uid] != (q, a):
                raise ValueError('Inconsistent ID '+uid)
            copies[uid] += 1
    assert len(copies) == 17917 and set(copies.values()) == {100}
    answers = defaultdict(set)
    for q,a in by_id.values():
        answers[q].add(a)
    meta = dict(source=URL, sha256=SHA, license_on_card='Apache-2.0', rows=copies.total(),
                ids=len(by_id), copies_per_id=100, distinct_prompt_answers=len(set(by_id.values())),
                distinct_prompts=len(answers), multiple_labels=sum(len(s)>1 for s in answers.values()))
    print('Release', meta, flush=True)
    return by_id, meta


def prepare(out):
    by_id, meta = load()
    refs = read(EVAL)
    assert digest(EVAL) == json.loads((EVAL.parent/'sources.json').read_text())['sha256']
    benchmarks = Benchmarks(refs)
    rows, audits = [], {}
    for uid, (prompt,a) in sorted(by_id.items()):
        raw = prompt[len(PREFIX):-len(SUFFIX)].strip()
        q, _ = cleaned(raw)
        i = 'dapo-'+uid
        row = dict(id=i, source='BytedTsinghua-SIA/DAPO-Math-17k', question=q, answer=a)
        rows.append(row)
        check = detect(q)
        if not 30 <= len(q) <= 3000 or any(tag in q for tag in ('http','![','<img')):
            check.flag('length_or_image', len(q), certain=True)
        if (m := RESIDUE.search(q)):
            check.flag('format_conflict',m.group()[:90])
        # At this magnitude conversions via binary64 can silently change the integer.
        if abs(int(a)) >= 2**53:
            check.flag('check_large_integer', a)
        benchmarks.compare(q, tokens(q), check)
        audits[i] = check
    print('Checking eval, SFT and intra-dataset duplicates', flush=True)
    sft = list(sft_rows())
    sft_keys = {norm_key(q) for _,q in sft}
    for row in rows:
        if norm_key(row['question']) in sft_keys:
            audits[row['id']].flag('sft_words', certain=True)
    deduplicate(rows, audits, sft)
    keep = [r for r in rows if audits[r['id']].status == 'keep']
    assert len({tokens(r['question']) for r in keep}) == len(keep)
    for r in keep:
        q = r['question']
        assert cleaned(q)[0] == q
        chat = messages(q)[0]['content']
        assert chat.count(r'\boxed') == 1 and chat == q+'\n'+INSTRUCTION
        assert PREFIX not in chat and SUFFIX not in chat
    dump(out/'keep.jsonl', keep)
    dump(out/'audit.jsonl', (dict(**r, status=audits[r['id']].status, **vars(audits[r['id']])) for r in rows))
    ev = Counter()
    for a in audits.values():
        for name in ('eval_overlap','eval_exact'):
            ev.update({label.split('/')[0] for label in a.evidence.get(name,[])})
    report = dict(utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), official=meta,
                  counts=Counter(a.status for a in audits.values()), flags=Counter(f for a in audits.values() for f in a.reject+a.review),
                  eval_references=Counter(r['benchmark'] for r in refs), eval_flags_by_benchmark=ev,
                  eval_sha256=digest(EVAL), sft_reference=str(SFT), sft_questions=len(sft),
                  instruction=INSTRUCTION, files={p.name:digest(p) for p in out.iterdir()},
                  code={p.name:digest(p) for p in [Path(__file__),CPU/'rules.py',CPU/'matching.py',
                                                  CPU/'prompt_format.py',CPU/'build.py',HERE.parents[1]/'common.py']})
    (out/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report['counts'],report['flags'],ev,flush=True)


if __name__ == '__main__':
    dest = HERE/'v1'
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        prepare(Path(tmp))
        Path(tmp).rename(dest)

