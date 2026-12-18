"""Independent checks for several OMEGA families with simple deterministic verifiers."""
import ast
import math
import re
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np

PROB_TAIL = r'If the probability can be written as the form $\frac{m}{n}$, where $m$ and $n$ are relatively prime integers, find $m + n$.'
PROB = re.compile(r"What is the probability of such event happening: Form a word by randomly choosing ([234]) letters from the multiset \{([a-z]: \d+(?:, [a-z]: \d+)*)\}, shuffle the letters in the word, what is the probability of (.+)\?")
SHUFFLE = re.compile(r"(exact|at least) (\d+) letter '([a-z])' remains in the same position")
NONE = re.compile(r"no letter '([a-z])' occupy any of their original positions")


@lru_cache(None)
def shuffled_answer(k, tiles, mode, amount, target):
    # Physical tiles are distinct when sampled. Compare printed letters after a random permutation.
    success = total = 0
    for hand in combinations(tiles,k):
        for shuffled in permutations(hand):
            hits = sum(a==b and (target is None or target==a) for a,b in zip(hand,shuffled))
            success += (hits>=amount if mode=='at least' else hits==amount)
            total += 1
    value = Fraction(success,total)
    return value.numerator + value.denominator


def probability(q):
    m = PROB.fullmatch(q)
    if not m:
        return None
    k, inventory, event = m.groups()
    tiles = ''.join(s*int(n) for s,n in re.findall(r'([a-z]): (\d+)',inventory))
    if len(tiles)>12 or len(tiles)<int(k):
        return None
    if event=='no same letter remains in its original position':
        mode, hits, target = 'exact',0,None
    elif detail:=NONE.fullmatch(event):
        mode, hits, target = 'exact',0,detail[1]
    elif detail:=SHUFFLE.fullmatch(event):
        mode, hits, target = detail.groups()
    else:
        return None
    return shuffled_answer(int(k),tiles,mode,int(hits),target)


def check_numeric(q):
    text = ' '.join(q.split())
    if q.endswith(PROB_TAIL):
        return 'probability',probability(q[:-len(PROB_TAIL)].strip())
    if m:=re.fullmatch(r'(?:Find|What is) the second-largest prime factor of (\d+)[.?]',text):
        n=int(m[1])
        if n>10**12:
            return None,None
        primes=[]
        f=2
        while f*f<=n:
            if n%f==0:
                primes.append(f)
                while n%f==0:
                    n//=f
            f+=1 if f==2 else 2
        if n>1:
            primes.append(n)
        return 'prime_factor',primes[-2] if len(primes)>1 else None
    if m:=re.fullmatch(r'(?:Calculate|What is|Find|Compute|Determine) the (?:highest|greatest) common (?:factor|divisor) of (\d+) and (\d+)[.?]',text):
        return 'gcd',math.gcd(int(m[1]),int(m[2]))
    if m:=re.fullmatch(r'Supposing you start in the bottom left \(0, 0\) cell of a (\d+)x(\d+) grid, what is minimum number of steps you can take to get to \((\d+), (\d+)\), if your only valid moves are to move over (\d+) squares in one direction and over (\d+) squares in a perpendicular direction \(at once\)\? \(Assume you cannot move off the grid\.\)',text):
        w,h,x,y,u,v = map(int,m.groups())
        def moves(w,h):
            visited={(0,0)}
            queue=[(0,0,0)]
            for i,j,n in queue:
                if (i,j)==(x,y):
                    return n
                for a,b in [(u,v),(v,u)]:
                    for s in [-a,a]:
                        for t in [-b,b]:
                            p=(i+s,j+t)
                            if 0<=p[0]<w and 0<=p[1]<h and p not in visited:
                                visited.add(p)
                                queue.append((*p,n+1))
            return None
        answers={moves(w,h),moves(h,w)}-{None}
        return 'grid',next(iter(answers)) if len(answers)==1 else None
    mat = re.search(r'\[\[(?:[-0-9,\s\[\]]+)\]\]',text)
    if not mat:
        return None,None
    if not re.search(r'(?i)\b(?:rank of|rounded (?:largest singular value|sum of all singular values|difference between the largest and smallest singular values))\b',text):
        return None,None
    try:
        z=np.array(ast.literal_eval(mat[0]),dtype=np.float64)
    except (ValueError,SyntaxError):
        return 'matrix',None
    if z.ndim!=2 or max(z.shape)>12:
        return 'matrix',None
    if 'rank of' in text.lower():
        # Exact Gaussian elimination over rational numbers.
        matrix=[[Fraction(int(e)) for e in row] for row in z]
        rank=0
        for j in range(z.shape[1]):
            pivot=next((i for i in range(rank,len(matrix)) if matrix[i][j]),None)
            if pivot is None:
                continue
            matrix[rank],matrix[pivot]=matrix[pivot],matrix[rank]
            for i in range(rank+1,len(matrix)):
                factor=matrix[i][j]/matrix[rank][j]
                matrix[i]=[v-factor*p for v,p in zip(matrix[i],matrix[rank])]
            rank+=1
        return 'rank',rank
    vals=np.linalg.svd(z,compute_uv=False)
    if 'rounded largest' in text.lower():
        number=vals[0]
    elif 'rounded sum' in text.lower():
        number=vals.sum()
    else:
        number=vals[0]-vals[-1]
    return 'singular_value',None if abs(number%1-.5)<1e-7 else round(float(number))
