"""Recheck runtime train and eval prompts for the byte-preserving subset."""
from verify import (BASE, EVAL, CANONICAL, compare, digest, read, metadata, write_checked,
                    json, Counter, tr, mg, ev, INSTRUCTION)
from pathlib import Path

report=json.loads((BASE/'preflight_report.json').read_text())
for k,v in report['outputs'].items():
    assert digest(BASE/(k+'.jsonl'))==v
counts=Counter()
for ref in ('aime_2025','aime_2026'):
    questions={x['ref']:x['question'] for x in read(EVAL) if x['benchmark']==ref}
    for prob in ev._load_matharena('MathArena/'+ref):
        compare(questions[prob.problem_id],prob.messages)
        counts['aime_reference']+=1
assert counts['aime_reference']==60
sizes=[]
rows=read(BASE/'checked_keep.jsonl')
for r,c in zip(rows,read(BASE/'checked_chat.jsonl'),strict=True):
    a=r['answer']
    assert CANONICAL.fullmatch(a) and c['reference']==a and c['id']==r['id']
    sizes.append(compare(r['question'],c['messages']))
    for body,ok in [(r'\boxed{'+a+'}',True),(r'\boxed{'+str(int(a)+1)+'}',False),(a,False)]:
        train=tr.is_correct(body,a)
        assert train==mg.is_correct(body,a) and train[0]==ok
        counts['grade_tests']+=1
assert len(set(x['id'] for x in rows))==len(rows)==report['candidate_size']
assert len(set(x['question'] for x in rows))==len(rows)
counts.update(prompts=len(sizes),min_tokens=min(sizes),max_tokens=max(sizes),negative=sum(int(x['answer'])<0 for x in rows),above_999=sum(int(x['answer'])>999 for x in rows))
record=dict(counts=counts,instruction=INSTRUCTION,hashes={f.name:digest(f) for f in (BASE/'preflight_report.json',Path(__file__),BASE/'verify.py',BASE/'verified.json')})
print(metadata(record))
write_checked('checked_verified.json',metadata(record))
