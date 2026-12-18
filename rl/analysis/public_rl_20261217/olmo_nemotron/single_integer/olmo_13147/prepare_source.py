"""Build the literal 13,147-question OLMo cohort. No intersection with Granite RL prompts."""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from filter_olmo import RAW, PLAIN, CANONICAL, ANALYSIS, group, original, source, key, read
from prompt_format import cleaned, RESIDUE
from rules import detect, tokens
from build import sft_rows, SFT, EVAL, digest
from matching import Benchmarks, deduplicate

SOURCES = {'omega-combined-no-boxed':'OMEGA', 'rlvr_orz_math_57k_collected':'ORZ',
           'DAPO-Math-17k-Processed':'DAPO', 'MathSub-30K':'Klear', 'AceReason-Math':'AceReason'}
GENERIC = re.compile(r'(?<=[.?!。])\s+(?:Please )?(?:express|provide|give|enter|write|submit|return) (?:your|the) (?:final )?answer as (?:a (?:single )?(?:number|numerical value|whole number|integer)|an integer)\s*[.!]\s*$', re.I)


def tidy(q):
    text, edits = cleaned(q)
    m = GENERIC.search(text)
    if m:
        edits.append(m.group().strip())
        text = text[:m.start()].strip()
    return text,edits


def write_checked(name, text):
    path = BASE/name
    if not path.exists():
        with path.open('x') as fp:
            fp.write(text)
    if path.read_text() != text:
        raise ValueError(f'Result mismatch: {name}')
    return digest(path)


def lines(rows):
    return ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n' for r in rows)


def metadata(obj):
    return json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n'


def build():
    raw = read(RAW)
    pool, all_integers = defaultdict(list), defaultdict(set)
    non_plain = defaultdict(set)
    counts = Counter()
    for j,x in enumerate(raw):
        q,a = original(x)
        h = key(tidy(q)[0])
        if PLAIN.fullmatch(a):
            all_integers[h].add(int(a))
        elif group(x):
            non_plain[h].add(a)
        if group(x):
            counts['band'] += 1
            if PLAIN.fullmatch(a):
                counts['integer_rows'] += 1
                pool[q].append(dict(row=j,correct=int(x['total_correct_rollouts']),
                                    dataset=SOURCES[source(x)],answer=a))
    assert len(raw)==30180 and counts['band']==20678 and counts['integer_rows']==16288
    assert len(pool)==13149
    questions, flags, conflicts = [], {}, []
    refs = Benchmarks(read(EVAL))
    for q, group_rows in pool.items():
        if len({int(v['answer']) for v in group_rows})>1:
            conflicts.append(dict(q=q,records=group_rows))
            continue
        a = group_rows[0]['answer']
        pid = 'olmo_math_%05d'%group_rows[0]['row']
        text, edits = tidy(q)
        h = key(text)
        audit = detect(text)
        if len(text)<30 or len(text)>3000:
            audit.flag('length',len(text))
        if any(not CANONICAL.fullmatch(v['answer']) for v in group_rows):
            audit.flag('noncanonical_integer', a)
        if len(all_integers[h])!=1:
            audit.flag('conflicting_integer',sorted(all_integers[h]))
        if non_plain[h]:
            audit.flag('alternate_raw_format',sorted(non_plain[h]))
        if (match:=RESIDUE.search(text)):
            audit.flag('residual_prompt',match.group()[:100])
        if re.search(r'(?im)^\s*(user|system|assistant|tool)\s*:|<\|[^>]+?\|>',text):
            audit.flag('embedded_role')
        refs.compare(text,tokens(text),audit)
        flags[pid] = audit
        questions.append(dict(id=pid,question=text,answer=a,source='olmo_think/'+group_rows[0]['dataset'],
                              records=group_rows,raw_question=q,removed=edits))
    assert len(conflicts)==2 and len(questions)==len(flags)==13147
    print('checking decontamination and duplicates', flush=True)
    deduplicate(questions,flags,sft_rows())
    for r in questions:
        f = flags[r['id']]
        r.update(basic_reject=f.reject,basic_review=f.review,evidence=f.evidence)
    counts.update(questions=len(questions),conflicts=len(conflicts),edited=sum(bool(r['removed']) for r in questions))
    files = {'source.jsonl':write_checked('source.jsonl',lines(questions)),
             'conflicts.jsonl':write_checked('conflicts.jsonl',lines(conflicts))}
    inputs = {p.name:digest(p) for p in [RAW, EVAL, *sorted(SFT.glob('*.parquet')),
                                         *[ANALYSIS/'cpu_filter'/n for n in ('rules.py','matching.py','prompt_format.py')]]}
    write_checked('source_metadata.json',metadata(dict(
        revision=json.loads((BASE.parents[2]/'revisions.json').read_text())['dolcit'],inputs=inputs,
        counts=counts,files=files)))
    print(counts)
    print(Counter(f.status for f in flags.values()))
    print(Counter(t for f in flags.values() for t in f.reject+f.review).most_common())


if __name__=='__main__':
    build()
