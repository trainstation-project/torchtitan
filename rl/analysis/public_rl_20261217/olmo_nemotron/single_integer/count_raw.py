"""Counts for OLMo alone. No Granite question matching or quality filters."""
from collections import Counter, defaultdict
from filter_olmo import RAW, PLAIN, group, key, original, read


def count(rows, fn):
    by_question = defaultdict(set)
    for q, a in rows:
        by_question[fn(q)].add(a)
    conflict = sum(len(g)>1 for g in by_question.values())
    return dict(unique=len(by_question), conflicting=conflict, unambiguous=len(by_question)-conflict)


if __name__ == '__main__':
    band = [r for r in read(RAW) if group(r)]
    pure = [(q,int(a)) for q,a in map(original,band) if PLAIN.fullmatch(a)]
    print('OLMo 1–5/8',len(band),'integer',len(pure),'negative',sum(a<0 for q,a in pure))
    print('by hits',Counter(int(r['total_correct_rollouts']) for r in band if PLAIN.fullmatch(original(r)[1])))
    for label,rows in [('integer',pure),('0–999',[(q,a) for q,a in pure if 0<=a<=999])]:
        print(label,len(rows),'literal',count(rows,lambda q:q),'normalized',count(rows,key))
