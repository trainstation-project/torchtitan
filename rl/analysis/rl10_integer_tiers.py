"""Split a frozen 32K complete-pair snapshot by answer type. Never change an installed pool."""
from pathlib import Path
import json, sys
from collections import Counter
from rl10_data_audit import REPLAY, INPUT, rows, sha, family
from audit_screen import normalize_integer, correct

def split(path):
    info=json.loads((path/'summary.json').read_bytes())
    assert sha(INPUT.read_bytes())==info['input_sha256']
    def load(name):
        body=(path/(name+'.jsonl')).read_bytes()
        assert sha(body)==info['exports'][name]['sha256']
        return rows(body)
    questions=load('contrast')
    flags={s['id']:s['flags'] for s in load('breakdown')}
    answers=rows((REPLAY/'outcomes.jsonl').read_bytes())[:info['prefix']]
    assert len(answers)==info['prefix'] and list(flags)==[x['problem_id'] for x in answers]
    lookup={x['problem_id']:x for x in answers}
    files={s:[] for s in ('candidates','no_integer_negative','repeat_integer','audit')}
    for r in questions:
        q=r['id']
        a=lookup[q]
        assert normalize_integer(str(r['answer'])) is not None
        rejected=[]
        for y,p,f in zip(a['rewards'],a['predictions'],a['finish'],strict=True):
            assert correct(p,r['answer'])==y
            if not y and f=='stop':
                rejected.append(p)
        assert len(rejected)==a['wrong_finished32']>0 and sum(a['rewards'])==a['correct32']>0
        ok=False
        for s in rejected:
            try:
                if s and normalize_integer(s) is not None:
                    ok=True
            except (ValueError,OverflowError):
                pass
        tag='no_integer_negative' if not ok else 'repeat_integer' if flags[q] else 'candidates'
        if tag=='repeat_integer': assert flags[q]==['same_wrong_three']
        files[tag].append(r)
        files['audit'].append(dict(id=q,source=family(r['source']),right=a['correct32'],tier=tag,wrong_predictions=rejected,flags=flags[q]))
    assert len(set(x['id'] for name,v in files.items() if name!='audit' for x in v))==len(questions)
    summary={}
    for key,v in files.items():
        filt=files['audit'] if key=='audit' else [x for x in files['audit'] if x['tier']==key]
        assert len(v)==len(filt)
        raw=''.join(json.dumps(o,ensure_ascii=False)+'\n' for o in v).encode()
        summary[key]=dict(n=len(v),by_source=Counter(x['source'] for x in filt),correct=Counter(x['right'] for x in filt),sha256=sha(raw))
        out=path/(key+'.jsonl')
        if not out.exists():
            with out.open('xb') as f:f.write(raw)
        assert sha(out.read_bytes())==sha(raw)
    target=path/'integer_tiers.json'
    body=json.dumps(summary,indent=2,ensure_ascii=False)+'\n'
    if not target.exists():
        with target.open('x') as f:f.write(body)
    assert target.read_text()==body
    print(body)

if __name__=='__main__':
    split(Path(sys.argv[1]))
