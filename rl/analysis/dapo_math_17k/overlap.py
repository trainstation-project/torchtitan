"""Join DAPO against pinned local data. Only identical questions and labels reuse scores."""
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from prepare import CPU, HERE, digest, dump, read, norm_key, tokens, deduplicate, cleaned
from rules import Audit
from prompt_format import TRAIN_AIME

SCREEN = HERE.parent/'filters/mix11b-19bad46b-seed42-x4-mixed2000'
ENGINE = HERE.parents[1]/'grpo/rl10/engine.py'
POOL = CPU/'v1/keep.jsonl'
CAND = HERE/'v1/keep.jsonl'


def score(rows):
    hist = [0]*5
    contrast = 0
    for x in rows:
        c = sum(x['rewards'])
        hist[c] += 1
        contrast += 0 < c < x['finish'].count('stop')
    return dict(n=len(rows), correct_of_four=hist, mixed=sum(hist[1:4]), contrast=contrast,
                positive_only=sum(hist[1:4])-contrast, pass1=sum(i*v for i,v in enumerate(hist))/(4*len(rows)),
                truncated=sum(x['finish'].count('length') for x in rows)/(4*len(rows)))


def join(out):
    cfg, done = [json.loads((SCREEN/f).read_text()) for f in ('config.json','DONE.json')]
    assert digest(POOL)==cfg['input_sha256'] and digest(ENGINE)==cfg['grader_sha256']
    assert digest(TRAIN_AIME)==cfg['aime_sha256']
    assert digest(SCREEN/'outcomes.jsonl')==done['outcomes_sha256']
    assert digest(SCREEN/'selected.jsonl')==done['sha256']
    assert digest(CAND)==json.loads((HERE/'v1/report.json').read_text())['files']['keep.jsonl']
    pool, dapo = read(POOL), read(CAND)
    lookup = {r['question']: r for r in pool}
    by_words = {norm_key(r['question']): r for r in pool}
    by_tokens = {tokens(r['question']): r for r in pool}
    assert len(lookup)==len(by_words)==len(by_tokens)==len(pool)
    kinds, pairs, exact, rest = Counter(), [], {}, []
    for r in dapo:
        q = r['question']
        if q in lookup:
            old,kind = lookup[q],'exact'
        elif (key:=tokens(q)) in by_tokens:
            old,kind = by_tokens[key],'math_tokens'
        elif (key:=norm_key(q)) in by_words:
            old,kind = by_words[key],'words_only'
        else:
            rest.append(r)
            continue
        if r['answer']!=old['answer']:
            kind += '_different_answer'
        kinds[kind]+=1
        pairs.append(dict(dapo_id=r['id'], pool_id=old['id'], match=kind))
        if kind=='exact':
            exact[old['id']]=r['id']
    # Pool comes first. Set aside likely near-duplicates as well for the optional incremental subset.
    audits = {r['id']:Audit() for r in pool+rest}
    deduplicate(pool+rest, audits, [])
    extra = []
    for r in rest:
        a=audits[r['id']]
        if a.status=='keep':
            extra.append(r)
            kinds['unmatched']+=1
            pairs.append(dict(dapo_id=r['id'],pool_id=None,match='unmatched'))
        else:
            kinds['near']+=1
            pairs.append(dict(dapo_id=r['id'],pool_id=a.evidence['near_duplicate']['other'],match='near'))
    assert sum(kinds.values())==len(dapo)
    print('Matches',kinds,flush=True)
    dump(out/'matches.jsonl',pairs)
    dump(out/'incremental_candidates.jsonl',extra)
    random.Random(cfg['seed']).shuffle(pool)
    screen=sorted(read(SCREEN/'outcomes.jsonl'),key=lambda x:x['index'])
    assert len(screen)==done['screened']
    assert all(x['index']==i and x['problem_id']==pool[i]['id'] and len(x['rewards'])==4 for i,x in enumerate(screen))
    prefix=screen[:done['prefix']]
    assert score(prefix)['correct_of_four']==done['histogram']
    selected=read(SCREEN/'selected.jsonl')
    assert [pool[x['index']] for x in prefix if 0<sum(x['rewards'])<4]==selected
    all_hits=[x for x in screen if x['problem_id'] in exact]
    prefix_hits=[x for x in prefix if x['problem_id'] in exact]
    chosen=[r for r in selected if r['id'] in exact]
    assert len(chosen)==score(prefix_hits)['mixed']
    dump(out/'screened_mixed.jsonl',chosen)
    dump(out/'screened.jsonl',(dict(**x,dapo_id=exact[x['problem_id']]) for x in all_hits))
    # Keep the original IDs, sources and text so these rows pass the RL10 manifest check.
    dump(out/'exact_pool.jsonl',(r for r in pool if r['id'] in exact))
    rl9=read(HERE.parents[1]/'math_rl_set_guru_30b_02_08.jsonl')
    source_keys={(r['question'],r['answer']) for r in dapo}
    stats = dict(dapo=len(dapo),pool=len(pool),match_types=kinds,exact_pool_sources=Counter(r['source'] for r in pool if r['id'] in exact),
                 rl9_exact=sum((cleaned(r['question'])[0],r['answer']) in source_keys for r in rl9),rl9_n=len(rl9),
                 exact_screen_prefix=score(prefix_hits),exact_screen_including_prefetch=score(all_hits),
                 full_screen_prefix=score(prefix),screen=SCREEN.name,config=cfg,done=done,
                 hashes={p.name:digest(p) for p in [*out.iterdir(),Path(__file__)]})
    (out/'summary.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
    print({k:v for k,v in stats.items() if k not in ('hashes','config','done')},flush=True)


if __name__ == '__main__':
    dest = HERE/'overlap'
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        join(Path(temp))
        Path(temp).rename(dest)

