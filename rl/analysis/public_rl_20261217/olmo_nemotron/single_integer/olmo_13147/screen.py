"""Keep single-integer requests and quarantine uncertain, contaminated or malformed problems."""
import argparse
import json
import re
from collections import Counter

from prepare_source import (BASE, EVAL, read, metadata, write_checked, lines, key,
                            digest, Benchmarks, tokens, deduplicate, sft_rows)
from filter_olmo import classify, patterns, CANONICAL
from numeric_checks import PROB_TAIL, check_numeric
from prompt_format import messages
from rules import Audit

STOP = patterns({
    'non_integer_task':r'\b(?:how (?:can|could|should|would|did) (?:one|we|you|he|she|they|the)|how many and which|how many [^?.]{0,130}and (?:which|what|where|when|how|who)|and (?:also )?(?:which team|when and where|all possible ways of|the corresponding values|specify|describe|identify|explain|illustrate|list all)|describe (?:a|the|both|all|your)|give (?:a|the) strategy|provide (?:a|the) strategy|what is the (?:time of day|date|color|day of the week)|at what time|(?:how many|what is) [^?]{1,75}of each (?:type|denomination|color|kind|category)|determine (?:whether|how to)|possible answers are|(?:your|the) answer (?:in the form|as a simplified fraction)|in (?:binary|hexadecimal) notation)\b|[?？]\s*(?:also |then |please )?(?:describe|list|show|justify|state|provide a proof|give a reason|give an example|demonstrate|indicate|illustrate|identify|construct)\b',
    'picture_or_external':r'\b(?:fig\.|diagram|figure|drawing|illustration|image|pictured|pictured above|as shown|shaded|unshaded|picture|shown below|shown above|table (?:below|above)|following (?:table|chart|graph)|according to the graph|above (?:table|graph|chart)|the accompanying)\b|如图|图中|下图|上图',
    'multiple_or_proof':r'\b(?:give (?:an?|the) (?:explanation|proof|reason)|explain (?:your|how|the|why)|provide (?:an?|the) (?:explanation|proof|reason)|and (?:explain|describe|show|demonstrate|illustrate)|how (?:could|can) (?:this|it|you) be done|determine how and|state (?:all|both)|find (?:every|any)|(?:find|determine|give) (?:an? )?(?:possible |suitable )?(?:example|one of|pair of|two distinct|three distinct)|(?:which|what) (?:two|three|pair of|ordered|combinations|are)|find (?:the )?(?:positive |negative |rational |real |integer )*(?:solutions?|roots?) (?:of|to)|all such (?:values|pairs)|give (?:the )?coordinates|and (?:how|why|what) (?!many times as))\b|(?:\bsolve\b.{1,80}\band (?:give|find|calculate|determine)\b(?! the (?:sum|product|number|difference)))|几种.{0,15}分别|请说明|写出过程|给出理由|分别为多少',
    'non_numeric_or_format':r'\b(?:answer with (?:a )?(?:yes|true)|are there any|is there an? |which is (?:true|correct)|which of|choose (?:one|the correct)|which one|multiple choice|enter the (?:letter|index)|in the form of (?:a list|an ordered)|positive or negative|more than one answer|all that apply|a set of solutions|answer with a (?:word|string)|give (?:your |the )?(?:final )?answer in (?:scientific|exponential) notation)\b|(?:^|\s)\(?A[.)、].{1,200}\s\(?B[.)、].{1,200}\s\(?C[.)、]|(?:^|\s)\(?[aA]\).{1,700}?\s\(?[bB]\)|下列|选项|正确的是|多选|单选',
    'translation_or_solution':r'\b(?:translat(?:e|ed|ing|ion|or)|untranslated|as requested|ignore (?:the |all )?(?:previous|prior)|language model|output (?:the |only )?translation|answer key|solution follows|official solution|final answer is|correct answer is|here is the solution|problem statement:|step by step|as an ai)\b|翻译|参考答案|思考过程|\x08|<\|',
    'ambiguous_request':r'\b(?:determine one of|give (?:just )?one (?:example|possible|solution)|one possible answer|output any|any valid|any such|one such example|what could (?:be|the)|what is one possible|(?:can|could) you (?:give|construct)|which combination|if so[, ]|if yes[, ]|whether or not)\b',
    'question_after_instruction':r'(?:\?|？)\s*(?:and |also |then )?(?:what|find|determine|calculate|compute|how|why|give|explain|is it|are there|prove)\b',
    'defective_template':r'\b(?:largest positive integer m such that m\^.*multiple of p\^|find the minimal m for this p|largest eigenvalue by absolute value|the translation result directly)\b',
})
SUFFICIENT = patterns({
    'direct_count':r'\b(?:how often does|how many|the expected number of|what is (?:the )?(?:least|greatest|largest|smallest) (?:possible )?(?:number|integer)|(?:greatest|highest) common (?:factor|divisor)|(?:least|lowest) common multiple)\b',
    'single_integer_request':r'\b(?:find|give|calculate|determine|compute|what is) (?:this|the|that) (?:positive |unique |unknown |original |missing |least |largest |greatest )*(?:integer|number|remainder|digit|rank|denominator|numerator)\b|\b(?:integer (?:value )?closest to|nearest whole number|nearest integer|rounded (?:difference|sum|largest|value))\b|最大(?:的)?正整数|最小(?:的)?正整数',
    'scalar_expression':r'(?:^|[.;!?:]\s+|\bthen )\s*(?:please )?(?:compute|what is|evaluate|calculate|find|determine|return) (?:the (?:value of |quantity ))?(?:\\?\(\s*|\$\s*|\[)?(?:[a-z]|\\(?:l?floor|l?ceil|sum|prod|binom|det|gcd|lcm|sqrt|frac)|\d)[^,;?!:]{0,90}\s*[.?!]?\s*$',
    'integer_reduction':r'(?:\b(?:compute|calculate|return|determine|give|report|find|what is|evaluate|output) (?:the )?(?:value of )?[a-z]\s*(?:\+|-|\*|\\times|\\cdot)\s*[a-z](?:\s*[+\-]\s*[a-z])?\s*[.?!]?$|\b(?:find|determine|compute|calculate) (?:the )?(?:sum|product|difference) of (?:its|the|these|their)\b|\\lfloor.{1,65}\\rfloor\s*[.?!]?$)',
    'matrix_scalar':r'\b(?:determinant of (?:this|the)|rank of (?:this|the|matrix)|det\(a\)|compute \|a\| for the matrix|(?:sum|trace) of (?:absolute values of )?all (?:entries|eigenvalues)|trace \(sum of diagonal elements\)|sum of absolute values of all eigenvalues)\b',
})
# Manual adjudication of known risks only, never edit a question or its answer.
REVIEW_IDS = {
    2195:'contest administration text', 28120:'two distances', 28299:'three regions',
    29678:'asks for a proof', 30135:'asks for both product and sum',
    2795:'malformed divisor request', 29908:'asks for ratio and sum',
    8913:'two output formats', 3223:'two output formats', 1785:'asks for ratio and sum',
}


def semantic(r):
    q = r['question']
    text = re.sub(r'\s+',' ',re.sub(r'\\[()[\]]|\$','',q)).strip()
    flags, signals = classify(r['raw_question'])
    flags = [v for v in flags if v!='no_clear_scalar_cue']
    flags.extend(t for t,p in STOP.items() if p.search(text))
    if r['records'][0]['row'] in REVIEW_IDS:
        flags.append('manual_review')
    extra = [t for t,p in SUFFICIENT.items() if p.search(text)]
    if 'scalar_expression' in extra:
        # Only a math expression or symbol may follow the imperative.
        suffix = re.split(r'\b(?:compute|what is|evaluate|calculate|find|determine|return) ',text,flags=re.I)[-1]
        suffix = re.sub(r'\\[a-zA-Z]+','',suffix)
        if re.search(r'[a-zA-Z]{3,}|[,;:]|\b(?:and|or)\b',suffix):
            extra.remove('scalar_expression')
    signals.extend(extra)
    if not signals:
        flags.append('no_clear_scalar_cue')
    return flags,signals


def check():
    inputs = read(BASE/'source.jsonl')
    assert digest(BASE/'source.jsonl')==json.loads((BASE/'source_metadata.json').read_text())['files']['source.jsonl']
    refs = Benchmarks(read(EVAL))
    pool, audits = [], {}
    for r in inputs:
        q,a = r['question'],r['answer']
        flags, signals = semantic(r)
        numeric, val = check_numeric(q) if r['source']=='olmo_think/OMEGA' else (None,None)
        if numeric:
            if val==int(a):
                signals.append('verified_'+numeric)
                flags = [v for v in flags if v!='no_clear_scalar_cue']
            else:
                flags.append('uncertain_numeric' if val is None else 'numeric_mismatch')
        basic=r['basic_reject']+r['basic_review']
        # All overlap is confined to one stock m+n sentence. Test the actual problem
        # against every benchmark again. Never strip the conversion from exported text.
        template_only=False
        if (basic==['eval_overlap'] and numeric=='probability' and val==int(a)
            and r['evidence']['eval_overlap']=={'aime_2024/61':[13,52,18,73]}
            and q.endswith(PROB_TAIL)):
            stem=q[:-len(PROB_TAIL)].strip()
            check2=Audit()
            refs.compare(stem,tokens(stem),check2)
            if check2.status=='keep':
                template_only=True
                basic=[]
        r.update(semantic_flags=flags,signals=signals,numeric_check=numeric,computed=val,
                 template_only=template_only,remaining_flags=basic)
        if not basic and not flags:
            pool.append(r)
            audits[r['id']]=Audit()
    # Recheck the combined result including the newly reviewed templates.
    deduplicate(pool,audits,sft_rows())
    for r in inputs:
        a=audits.get(r['id'])
        if a and a.status!='keep':
            r['remaining_flags']=a.reject+a.review
            r['extra_evidence']=a.evidence
        r['status']='review' if r['remaining_flags'] or r['semantic_flags'] else 'keep'
    return inputs


def report(rows,save):
    selected = []
    chat = []
    counts = Counter()
    for r in rows:
        counts['input']+=1
        if not r['basic_reject'] and not r['basic_review']:
            counts['base_pass']+=1
        if r['template_only']:
            counts['eval_template_rechecked']+=1
        if not r['remaining_flags']:
            counts['after_basic']+=1
            if 'no_clear_scalar_cue' in r['semantic_flags'] and len(r['semantic_flags'])==1:
                counts['unclear']+=1
            elif r['semantic_flags']:
                counts['semantic_risks']+=1
        if r['status']!='keep':
            continue
        q,a = r['question'],r['answer']
        assert CANONICAL.fullmatch(a)
        counts['keep']+=1
        counts['template_keep']+=r['template_only']
        counts['verified_numeric']+=int(r['numeric_check'] is not None)
        counts['edited']+=int(bool(r['removed']))
        counts['range_0_999']+=int(0<=int(a)<=999)
        counts['negative']+=int(int(a)<0)
        counts['above_999']+=int(int(a)>999)
        selected.append({k:r[k] for k in ('id','source','question','answer')})
        chat.append(dict(id=r['id'],messages=messages(q),reference=a))
    assert len(selected)==len({key(r['question']) for r in selected})==counts['keep']
    kept = [r for r in rows if r['status']=='keep']
    review = [r for r in rows if r['status']=='review']
    assert len(selected)+len(review)==13147
    assert counts['keep']+counts['unclear']+counts['semantic_risks']==counts['after_basic']
    print(counts)
    print('sources', Counter(r['source'] for r in kept))
    print('signals',Counter(r['signals'][0] for r in kept))
    print('numeric',Counter(r['numeric_check'] for r in kept if r['numeric_check']))
    print('other',Counter(t for r in review if not r['remaining_flags'] for t in r['semantic_flags']))
    if save:
        clean = [x for x,r in zip(selected,kept,strict=True) if not r['template_only']]
        files = {}
        for name,data in [('keep',selected), ('chat',chat),('review',review),
                          ('no_template_overlap',clean),('audit',rows)]:
            files[name]=write_checked(name+'.jsonl',lines(data))
        report_data = dict(counts=counts,by_source=Counter(r['source'] for r in kept),
                           numeric_checks=Counter(r['numeric_check'] for r in kept if r['numeric_check']),
                           primary_reason=Counter((r['remaining_flags']+r['semantic_flags'])[0] for r in review),
                           inputs={p.name:digest(p) for p in [BASE/'source.jsonl',BASE.parent/'filter_olmo.py',
                                   BASE/'prepare_source.py',BASE/'numeric_checks.py',BASE/'screen.py']},
                           outputs=files)
        write_checked('summary.json',metadata(report_data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    report(check(),p.parse_args().save)
