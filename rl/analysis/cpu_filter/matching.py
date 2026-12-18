"""Prompt-only comparisons. Inverted indices never include grader instructions."""
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from rules import tokens

def windows(items,n):
    return {tuple(items[i:i+n]) for i in range(len(items)-n+1)}

def words(s):
    return re.findall('[a-z0-9]+',s.lower())


class Benchmarks:
    def __init__(self, records):
        self.exact=defaultdict(list)
        self.by8=defaultdict(list)
        self.by5=defaultdict(list)
        self.sizes={}
        for item in records:
            label=item['benchmark']+'/'+item['ref']
            q=item['question']
            t=tokens(q)
            if not t or label in self.sizes:raise ValueError(label)
            self.exact[t].append(label)
            w8=windows(words(q),8)
            t5=windows(t,5)
            self.sizes[label]=(len(w8),len(t5))
            for x in w8:self.by8[x].append(label)
            for x in t5:self.by5[x].append(label)

    def compare(self,q,t,audit):
        if t in self.exact:
            audit.flag('eval_exact',sorted(self.exact[t]),certain=True)
        # Coverage is directional. The denominator is always distinct grams of
        # the reference problem. Require several 5-token windows on the math side.
        h8=Counter(k for x in windows(words(q),8) for k in self.by8.get(x,()))
        h5=Counter(k for x in windows(t,5) for k in self.by5.get(x,()))
        evidence={}
        for k in sorted(h8.keys()|h5.keys()):
            n8,n5=self.sizes[k]
            if (n8 and 100*h8[k]>=15*n8) or (h5[k]>=6 and 100*h5[k]>=55*n5):
                evidence[k]=[h8[k],n8,h5[k],n5]
        if evidence and t not in self.exact:
            audit.flag('eval_overlap',evidence)


def signature(t):
    # Only candidate generation for the fuzzy audit. Ignore Case in English,
    # keep digits, signs and the whole ordered sequence of operators.
    return tuple(v for v in t if v[0].isdigit() or v in
                 ('+','-','/','=',':','*','<','>','^','_','%',r'\frac',r'\sqrt',
                  r'\times',r'\cdot',r'\div',r'\le',r'\ge',r'\ne','!','|'))


def deduplicate(rows, audits, sft_items):
    keys=defaultdict(list)
    for r in rows:
        keys[tokens(r['question'])].append(r)
    hits=0
    for pid,q in sft_items:
        key=tokens(q)
        if key in keys:
            for row in keys[key]:
                target=audits[row['id']]
                if 'sft_match' not in target.evidence:
                    target.flag('sft_match',pid,certain=True)
                    hits+=1
    print('additional SFT matches',hits,flush=True)
    # Prefer an otherwise clean row. Conflicting labels are never resolved by
    # source order. A near match is not grounds for deletion.
    buckets=defaultdict(list)
    for t,cluster in keys.items():
        by_id=lambda row: (bool(audits[row['id']].reject),bool(audits[row['id']].review),row['id'])
        first,*rest=sorted(cluster,key=by_id)
        if len({r['answer'] for r in cluster})>1:
            for r in cluster:
                audits[r['id']].flag('answer_conflict',[other['id'] for other in cluster if r!=other])
            continue
        for r in rest:
            audits[r['id']].flag('format_duplicate',first['id'],certain=True)
        if audits[first['id']].status!='keep' or len(t)<22:continue
        sig=signature(t)
        if len(sig)>=3:
            buckets[sig].append((first['id'],t))
    for candidates in buckets.values():
        if len(candidates)<2: continue
        # At least two shared 7-token windows, roughly the same length, and
        # >=94% identical tokens by sequence alignment. Don't merge signs.
        key_by_id=dict(candidates)
        lookup=defaultdict(list)
        for rid,t in candidates:
            w=windows(t,7)
            hits=Counter(i for g in w for i in lookup.get(g,()) if len(lookup[g])<=64)
            for i,n in sorted(hits.items(),key=lambda it:(-it[1],it[0])):
                if n<2:break
                if audits[i].status!='keep':continue
                other=key_by_id[i]
                if min(len(t),len(other))<.88*max(len(t),len(other)):continue
                matcher=SequenceMatcher(None,t,other,autojunk=False)
                if matcher.quick_ratio()>=.94 and matcher.ratio()>=.94:
                    audits[rid].flag('near_duplicate',{'other':i,'ratio':round(matcher.ratio(),4)})
                    break
            if audits[rid].status=='keep':
                for g in w:lookup[g].append(rid)

