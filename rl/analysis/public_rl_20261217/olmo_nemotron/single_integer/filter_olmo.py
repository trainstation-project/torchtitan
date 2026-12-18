"""Offline selection from the existing 9,388 OLMo matches. Never changes the live pool."""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent
ANALYSIS = PREV.parents[1]
sys.path.insert(0, str(ANALYSIS/'cpu_filter'))
from prompt_format import cleaned, messages
from rules import tokens

CACHE = Path(os.environ.get("PUBLIC_RL_CACHE", "/tmp/shuo-rl-public-20261217"))
RAW = CACHE/'dolci_math.jsonl'
OLD = ANALYSIS/'cpu_filter/v1/keep.jsonl'
MATCH = PREV.parent/'olmo_math_matches.csv'
EXTRA = PREV/'extra.csv'
FLAGS = PREV/'additional_flags.csv'
PLAIN = re.compile(r'-?[0-9]+')
CANONICAL = re.compile(r'(?:0|-?[1-9][0-9]*)')


def key(q):
    return hashlib.sha256('\x1f'.join(tokens(q)).encode()).hexdigest()


def read_csv(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))


def read(p):
    with p.open() as fp:
        return list(map(json.loads,fp))


def group(raw):
    return raw['total_rollouts']==8 and 1<=raw['total_correct_rollouts']<=5


def source(raw):
    return raw['original_dataset'].split('/')[-1].removesuffix('_filtered')


def original(r):
    assert len(r['ground_truth']) == 1 and r['prompt'].startswith('user: ')
    return r['prompt'][6:].strip(), str(r['ground_truth'][0]).strip()


def records(raw):
    # Match by original row numbers even if an inherited reference was already normalized.
    local = {r['granite_id']:[int(n) for n in r['olmo_rows'].split('|')] for r in read_csv(MATCH)}
    assert len(local)==3740
    for row in read(OLD):
        if row['id'] in local:
            yield row, local[row['id']], 'matched'
    skip = {r['id'] for r in read_csv(FLAGS)}
    full = defaultdict(list)
    for i, row in enumerate(raw):
        if group(row):
            full[key(cleaned(original(row)[0])[0])].append(i)
    for r in read_csv(EXTRA):
        if r['status']!='keep' or r['id'] in skip or 'Think-1-5' not in r['labels'].split('|'):
            continue
        assert r['first_source']=='OLMo-Think'
        j = int(r['row_in_split'])
        q,_ = original(raw[j])
        q = cleaned(q)[0]
        digest, a = r['id'].split('.',1)
        assert digest==key(q)
        matched = full[digest]
        assert matched
        yield dict(id=f'olmo_math_{j:05}', question=q, answer=a,
                   source='olmo_think/'+source(raw[matched[0]])), matched, 'extra'


def patterns(rules):
    return {k:re.compile(v, re.I) for k,v in rules.items()}


# Quarantine uncertainty. These checks deliberately favor precision over recall.
RISK = patterns({
    'joined_questions':r'\band (?:what|how many|how much|how (?:he|she|they|we|to)|which of)\b|\bhow and how many\b|\b(?:untranslated|translated portion|translating the text as requested)\b|输出翻译结果',
    'several_parts':r'(?:^|[.;:\s])(?:\(\s*a\s*\)|a\)).{1,1300}?(?:^|[.;:\s])(?:\(\s*b\s*\)|b\))|(?:^|[.;:\s])\((?:i|1)\).{2,1300}?\((?:ii|2)\)|[?？].{1,}[?？]|(?:^|[.。:;])\s*[\(（]?[一1][、)）].{4,}[\(（]?[二2][、)）]',
    'list_or_set':r'\b(?:find|determine|compute|list|give|write|state|calculate|return|provide|solve for|specify) (?:all\b|both\b|each\b|(?:the )?(?:possible |real |integer |positive |ordered |distinct |corresponding )*(?:roots|solutions|values|pairs|numbers|triples|coordinates|integers|points|prices|dimensions|lengths|measures|angles|zeros|set of|range of)\b)|\bwhat are\b|\bfor (?:which|what) (?:real |positive |integer )?(?:numbers|integers|values)\b|\b(?:as a (?:list|set|pair|tuple|vector|matrix)|comma[- ]separated|ordered (?:pair|triple) as|all possible (?:answers|solutions)|list all)\b|分别求|求出?所有|各为多少|各是多少|解集',
    'multiple_targets':r'\b(?:find|compute|determine|give|return|submit|what is|calculate|evaluate|solve for) (?:the (?:values?|sum|product) of )?(?:[a-z]\s*(?:,|and)\s*)+[a-z]\b|\b(?:product and sum|sum and product|minimum and maximum|maximum and minimum|and (?:also |then )?(?:find|determine|calculate|solve|compute|evaluate) (?:the )?(?:other|second|corresponding|another))\b|\b(?:find|give|determine|calculate|what is) (?:the )?(?:coordinates?|vertex|extremum point|ordered pair|equation|slope and|length and|width and|perimeter and|area and|numerator and denominator)\b|分别是|依次是|并求|再求',
    'logical_or_proof':r'\b(?:prove|disprove|with proof|with a proof|provide a proof|give a proof|justify|show that|explain why|give an example|give a counterexample|construct an? |is it possible|does there exist|determine whether|decide whether|true or false|yes or no|which (?:combination|of the|statement|option|statements)|select all)\b|证明|求证|是否|判断|举例',
    'other_format':r'\b(?:decimal (?:places?|digits?)|to the nearest (?:hundredth|tenth|cent)|significant (?:figures?|digits?)|(?:your |the )?(?:answer|result) (?:as |in )?(?:a |an )?(?:decimal|ratio|fraction|percentage|percent|mixed number|interval|simplest radical|binary|roman numeral)|(?:output|return|write) (?:a |an |the )?(?:fraction|ratio|polynomial|sequence|expression|equation|set|array|list|vector|matrix)|include (?:the )?units|in (?:hh:mm|hours and minutes)|as a string|leading zeros?|leading zeroes)\b|保留.{0,4}小数|写成.{0,4}分数',
    'artifact':r'written part of the first round|(?:minutes|hours) of pure time|## problems|(?:^| )solution\s*[:：]|<\/?(?:user|think|assistant|system)>',
})
POSITIVE = patterns({
    'explicit_integer':r'\b(?:as (?:a |an )?(?:single |one |positive |negative |nonnegative |whole )*(?:integer|whole number|digit)|rounded? to (?:the )?nearest (?:whole number|integer)|round (?:.{0,40} )?to (?:the )?nearest (?:whole number|integer)|answer (?:is|must be|should be) (?:an? )?(?:single )?(?:integer|whole number)|integer answer|answer with -?1)\b|取整|四舍五入到整数',
    'count':r'\bhow many\b|\b(?:count|enumerate the number of)\b|\b(?:what is|find|determine|compute|calculate|give|return|report|obtain|find out|denote by [a-z]) (?:the )?(?:(?:total|greatest|least|largest|smallest|maximum|minimum|possible|exact|maximal|minimal|desired|positive|different) )*(?:number|count|quantity) of\b|多少(?:个|种|位|项|次|条|人|张|组|对)|有几(?:个|种|位|项|次|条|人|张|组|对)|共有多少|个数|种数',
    'integer_transform':r'\b(?:remainder (?:of|when|upon|after|if)|modulo [0-9]+|(?:answer|result|value|sum|output|return|compute|calculate|find).{0,50} (?:mod|\\bmod|\\pmod) *\{?[0-9]+|(?:last|units?|ones|tens|hundreds|final|rightmost) (?:decimal )?digit\b|(?:digit sum|sum of (?:all )?(?:the |its )?(?:decimal )?digits|floor of|ceiling of|integer part of|(?:largest |smallest |least |greatest |second[- ]largest )?prime factor of))\b|余数|个位数字|数位之和|各位数字之和',
    'integer_extremum':r'\b(?:find|determine|compute|calculate|what is|give|return) (?:the )?(?:(?:least|greatest|smallest|largest|minimum|maximum|minimal|maximal|possible|positive|nonnegative|non-negative|negative|even|odd|unique|such|consecutive|perfect|prime|[0-9]+-digit) )+(?:integer|prime|square number|whole number)\b|\b(?:least|greatest|smallest|largest|minimum|maximum) (?:possible )?(?:integral|integer) value|最大整数|最小正整数|最小整数',
    'one_sum':r'\b(?:return|report|compute|find|evaluate|calculate|give|determine|enter|what is|what.s|answer with|output|write|submit) (?:the )?(?:value of |sum )?(?:[0-9]*[a-z] *[+\-] *){1,5}[0-9]*[a-z](?= *[.?!,;:]| where | if |$)|\b(?:sum|product) of (?:all )?(?:the )?(?:positive |possible |distinct |such )*(?:integers|primes|digits|integer (?:solutions|values)|divisors|factors)\b|\b(?:numerator and (?:the )?denominator|numerator plus (?:the )?denominator)\b|求\s*[a-z]\s*\+\s*[a-z]',
    'single_value':r'\b(?:what is|find|compute|determine|calculate|evaluate|give|return) (?:the )?(?:maximum |minimum |smallest |largest |greatest |least |maximal |minimal |possible |exact |numerical |positive |absolute )*value of\b|\b(?:what is|compute|find|calculate|determine|give|return) (?:the )?(?:greatest |least |maximum |minimum |largest |smallest |possible |total )*(?:sum|product|difference|area|perimeter|volume|length|distance|measure|degree|determinant|trace|gcd|lcm|greatest common divisor|least common multiple|radius|diameter|height|cost|price) of\b|求.{0,28}(?:的值|最大值|最小值)',
})


def classify(q):
    text = re.sub(r'\\[()[\]]|\$','',q)
    text = re.sub(r'\s+', ' ', text).strip()
    flags = [t for t,p in RISK.items() if p.search(text)]
    signals = [t for t,p in POSITIVE.items() if p.search(text)]
    if not signals:
        flags.append('no_clear_scalar_cue')
    return flags, signals


def process():
    raw = read(RAW)
    assert len(raw)==30180 and sum(map(group,raw))==20678
    answers = defaultdict(set)
    for r in raw:
        q,a = original(r)
        if PLAIN.fullmatch(a):
            answers[key(cleaned(q)[0])].add(int(a))
    entries = list(records(raw))
    assert len(entries)==len({r['id'] for r,_,_ in entries})==9388
    assert len({key(r['question']) for r,_,_ in entries})==9388
    selected, audit = [], []
    for r, indices, origin in entries:
        q, a = r['question'], str(r['answer'])
        ids = [raw[i] for i in indices]
        assert all(map(group,ids))
        assert all(key(q) in {key(original(x)[0]),key(cleaned(original(x)[0])[0])} for x in ids)
        gold = [original(x)[1] for x in ids]
        tags, cues = classify(q)
        raw_ok = all(PLAIN.fullmatch(y) for y in gold)
        if not raw_ok:
            tags.insert(0,'non_literal_integer')
        elif not CANONICAL.fullmatch(a) or any(a!=y for y in gold):
            tags.insert(0,'noncanonical_or_mismatch')
        elif answers[key(q)]!={int(a)}:
            tags.insert(0,'conflicting_labels')
        if not tags:
            message = messages(q)
            assert len(message)==1 and message[0]['content'].count(r'\boxed{}')==1
            selected.append({name:r[name] for name in ('id','source','question','answer')})
        audit.append(dict(id=r['id'], origin=origin, source=sorted(set(map(source,ids))),
                          rows=indices, raw_gold=gold, raw_integer=raw_ok, question=q, answer=a,
                          status='review' if tags else 'keep', flags=tags, signals=cues))
    return selected,audit


def report(selected, audit, save=False):
    fit = [r for r in selected if 0<=int(r['answer'])<=999]
    group_of = {r['id']:r['origin'] for r in audit}
    summary = dict(total=len(audit), raw_integer=sum(r['raw_integer'] for r in audit),
                   kept=len(selected), in_0_999=len(fit),
                   negative=sum(int(r['answer'])<0 for r in selected),
                   above_999=sum(int(r['answer'])>999 for r in selected),
                   origin=Counter(group_of[r['id']] for r in selected),
                   by_primary=Counter(r['flags'][0] for r in audit if r['flags']),
                   by_signal=Counter(r['signals'][0] for r in audit if not r['flags']))
    print(json.dumps(summary,ensure_ascii=False))
    if save:
        def emit(name,body):
            p=HERE/name
            if not p.exists():
                with p.open('x') as fp:
                    fp.write(body)
            assert p.read_text()==body
        summary['sha256']={}
        for name,rows in [('single_integer',selected),('aime_range',fit),('audit',audit)]:
            body=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
            emit(name+'.jsonl',body)
            summary['sha256'][name]=hashlib.sha256(body.encode()).hexdigest()
        summary['inputs']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (RAW,OLD,MATCH,EXTRA,FLAGS)}
        emit('summary.json',json.dumps(summary,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    report(*process(),save=args.save)
