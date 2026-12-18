"""Static tests for single-integer maths prompts. No question or answer rewriting."""
from collections import defaultdict, Counter
from dataclasses import dataclass, field
import re
import unicodedata

@dataclass
class Audit:
    reject: list = field(default_factory=list)
    review: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def flag(self, reason, detail='', *, certain=False):
        target = self.reject if certain else self.review
        if reason not in target:
            target.append(reason)
        if detail:
            self.evidence[reason] = detail

    @property
    def status(self):
        return 'reject' if self.reject else 'review' if self.review else 'keep'


# Use explicit cue patterns. A generic word such as 'figure', 'choice', 'true'
# or 'prove' in the body of a story cannot by itself justify removal.
def patterns(pairs):
    return [(k, re.compile(v, re.I | re.M)) for k, v in pairs]


REJECT = patterns([
    ('graphic_code', r'\[\s*/?\s*asy\s*\]|\\(?:begin|end)\s*\{(?:asy|tikzpicture|picture|pspicture)\}|\\includegraphics\b|\\begin\{figure\*?\}|<image\b|\[/?img(?:\s|\]|=)|!\[|<img\b|(?:https?://|www\.)\S+'),
    ('graphic_reference', r'\b(?:as (?:shown|illustrated|pictured|depicted) (?:in (?:the )?)?(?:fig(?:ure)?\.?|diagram|picture|drawing|below|above)|(?:in|from|using|consider|see|refer to|according to|on) (?:the |this |the following |the given |the accompanying )?(?:diagram|fig\.|picture|drawing|figure)(?:\s+(?:below|above|shown|given|provided|\d+)|\s*[,.:])|(?:the|this|following|accompanying|given) (?:diagram|figure|picture|drawing) (?:below|above|shows|depicts|illustrates|at (?:the )?right)|(?:diagram|picture|graph|drawing|figure) (?:is )?(?:shown|given) (?:above|below)|see attached|image omitted|pictured (?:above|below))\b|(?:如图(?:所示)?|图中所示|下图|右图|左图|见图|上图)'),
    ('solved_or_key', r'^\s*(?:\*{1,2})?(?:the )?(?:answer|ans|答案|解答)\s*[:：]\s*\S|(?:here is|below is) (?:the|a) (?:proposed )?solution\s*:|^\s*(?:#+\s*)?(?:worked |step-by-step )?solution\s*:\s*\S'),
    ('choice_instruction',r'\b(?:choose|select) the (?:answer option|correct ones?)\b|(?:write down|enter|return) the (?:numbers|indices|letters) of (?:all |the |these )?(?:correct|true) (?:choices|options|statements)'),
    ('solution_text',r'<(?:paragraph_\d+|/?think|/?solution)>|\[hide(?:\]|=)|\breview and critique (?:the|this|a) solution\b|(?:^|\n)[ \t]*(?:\*{0,2})(?:solution|worked solution|solution sketch|official answer|solu[cç][aã]o|解答|解析|参考答案|答案)\s*[:：] *\S|(?:^|[.?!]\s+)(?:the )?(?:final )?answer\s*[:=]\s*["$\\{( \t]*[-+]?\d'),
    ('choice_explicit',r'(?:choose|select|pick) (?:one of )?the (?:correct|best) (?:answer|option|choice)\b|(?:单项选择题|多项选择题|下列(?:选项|说法)中.{0,35}(?:正确|错误)的是)'),
    ('true_false',r'\b(?:true\s+(?:or|/)\s*false|true/false|yes\s*(?:or|/)\s*no)\s*[:?.,！!]|^\s*(?:determine|decide) (?:whether|if) .{0,60}(?:true or false)\b|判断(?:正误|对错)'),
    ('invalid_text',r'[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]|\?\?\?\?+|<\|(?:assistant|system|user|endoftext)\|>|\[(?:formula|image|equation) (?:missing|omitted)\]'),
])
REVIEW = patterns([
    ('graphic_cue',r'\b(?:diagram|sketch|drawing|picture|illustration|figure \d+|as (?:shown|illustrated|depicted)|(?:graph|plot) (?:above|below)|shaded (?:part|region|portion|area)|see fig\.)\b|阴影部分|如[下右左]图|图示'),
    ('solution_cue',r'\b(?:answer|ans)\s*[:：]|^\s*#{1,5}\s*(?:solution|answer)\b|^\s*(?:the )?(?:correct |final )?answer is\s*\$?\d|\b(?:only solution|we get the solution)\s*:\s*\$?\w+\s*='),
    ('ambiguity_cue', r'(?:provide|give|write|specify|submit) (?:any |only |just )?(?:one|an?) (?:possible |such |valid |suitable )?(?:example|answer|solution|instance|choice)\b|if (?:there is )?no .{0,45}(?:write|enter|return)\s*["“]?[Nn]o\b'),
    ('markup',r'<(?:br|hr)\s*/?>|(?:^\s*#{1,4}\s*(?:question|task|problem)\b)|\[(?:url|attach|attachment|img|size|color)(?:=|\])'),
    ('proof_or_boolean',r'\b(?:prove (?:or disprove|that|whether)|show that|justify whether|is (?:it|this|the following statement) true (?:that|or)|true or false|yes or no)\b|证明[：:]|求证|证明下列|判断是否|(?:^|\n)\s*(?:prove|disprove)\b'),
    ('option_cue',r'\bwhich (?:one )?of (?:these|the following)\b|\bmultiple[ -]choice\s+(?:question|problem)\b|(?:^|\s)(?:[A-D]\s*[.、:])\s*[^.\n]{1,55}\s+B[.、:]\s*.+\s+C[.、:]|下列各项|选项中|选出正确'),
    ('answer_cue',r'(?<![a-z])(?:answer|ans)\s*[:=]\s*(?!\\boxed\{\})(?:[\d$\\{"-])|\\(?:boxed|fbox)\s*\{\s*[^}\s]|(?<!\w)(?:the (?:correct|final) answer is|thus the answer is)\s+[$\\\d-]|^\s*(?:hint|answer key|proof)\s*[:.]|(?:答案|解答)\s*[:：]'),
    ('ocr_or_scrape',r'\b(?:ocr error|illegible|missing text|translation error|text missing|cannot be read)\b|[ÃÂ][^\x00-\x7f]|(?:â€|ï¿½)|\\(?:plus|minus|equal)\{\}|\\[a-z]{1,12}\s*\?\?\?|<[^>]{0,12}(?:table|mathml|span|div|/p|/td|/tr|sub|sup)\b|&(?:nbsp|amp|lt|gt|frac\d+|#\d+);|^\s*\d+(?:st|nd|rd|th)\s+[^\n]{0,45}\b(?:19|20)\d\d\b[^\n]{0,30}\bProblem\b'),
    ('malformed_tex',r'\\(?:dfrac|tfrac|frac|sqrt|binom)\s*(?:\{\s*\}|[,;:.?!$]|$)|\\(?:dfrac|tfrac|frac)\s*\{[^{}\n]{1,60}\}\s*\{\s*\}|\\(?:begin|end)\s*\{\s*\}|\\(?:frca|farc|fracfrac|sqrtt|sqtr|dfrca|beginbegin|leftright)\b|\\(?:left|right)\s*(?:$|\$)|(?:\^|_)\s*\{\s*\}'),
])
ENV = re.compile(r'\\(begin|end)\s*\{([^{}\n]{1,36})\}')
SEQS = re.compile(r'\\[()[\]]|\\[{}$]|\\\\|[{}$]')
CURRENCY = re.compile(r'(?<!\\)\$(?=\s*\d[\d,.]*(?:\s+(?:[A-Za-z]{2,})|[?.,!]?(?:$|\n)))')
OPS = str.maketrans({'−':'-', '–':'–','×':r'\times ', '÷':r'\div ', '≤':r'\le ', '≥':r'\ge ', '≠':r'\ne '})
PRESENT = re.compile(r'\\(?:left|right|displaystyle|textstyle|bigg?[lr]?|Bigg?[lr]?|qquad|quad)\b|\\[,;:!\s]|\$|\\[()[\]]')
LEAD = re.compile(r'^\s*(?:(?:Problem|Exercise|Question|Example|Task)\s*(?:#\s*)?\d{1,4}[.:)]|[0-9]{1,3}[.)])\s+(?=[A-Z])',re.I)
TAIL = re.compile(r'(?:\s*(?:\[(?:i|b)\])?(?:proposed|submitted) by [^\n]{1,140}|\s*(?:please )?(?:put|express|write|provide) (?:your |the )?(?:final )?answer (?:inside|in|within) (?:a )?\\boxed\{\}\.?)\s*$',re.I)
TOKEN = re.compile(r'\\[A-Za-z]+|\\.|[^\W\d_]+|\d+|[^\s]',re.UNICODE)
def tokens(q):
    """Comparison only. Preserve cases, variable names, signs, powers, decimal points and subscripts."""
    s = unicodedata.normalize('NFC',q).translate(OPS)
    s = TAIL.sub('',LEAD.sub('',s))
    s = PRESENT.sub(' ',s)
    s = re.sub(r'\\[dt]frac\b',r'\\frac',s)
    s = re.sub(r'\\(ge|le|ne)q\b',r'\\\1',s)
    return tuple(TOKEN.findall(s.strip().rstrip('?.。？')))


def broken_tex(q):
    stack=[]
    for kind,name in ENV.findall(q):
        if kind=='begin':
            stack.append(name)
        elif not stack or stack.pop()!=name:
            return 'mismatched environment '+name
    if stack:
        return 'unclosed environment '+stack[-1]
    depth=0
    fences=[]
    close={r'\)':r'\(',r'\]':r'\['}
    for t in SEQS.findall(q):
        if t=='{': depth+=1
        elif t=='}':
            depth-=1
            if depth<0:return 'unmatched }'
        elif t in close:
            if not fences or fences.pop()!=close[t]:return 'mismatched '+t
        elif t in close.values():
            fences.append(t)
    if depth:return 'unbalanced { }'
    if fences:return 'unclosed '+fences[-1]
    if SEQS.findall(q).count('$')%2 and SEQS.findall(CURRENCY.sub('',q)).count('$')%2:
        return 'unpaired $'
    if len(re.findall(r'\\left\b',q))!=len(re.findall(r'\\right\b',q)):
        return 'unmatched left/right'
    return ''


def detect(q):
    a=Audit()
    for group,certain in ((REJECT,True),(REVIEW,False)):
        for name,pattern in group:
            m=pattern.search(q)
            if m:
                a.flag(name,m.group()[:85],certain=certain)
    # Normalize only formatting around labels, not the source or the math itself.
    s=re.sub(r'\\(?:textbf|text|mathrm|mathbf|operatorname|bf|rm|boldsymbol)\s*\{?\s*',' ',q)
    s=re.sub(r'\\(?:quad|qquad|enspace|hspace\{[^}]*\}|,|;| )',' ',s)
    s=s.translate(str.maketrans('（）．：','().:')).replace('$',' ')
    # Require option labels in order, with a separator to avoid mistaking f(A), f(B), f(C).
    labels=re.findall(r'(?:^|[\s{\\,;])(?:\(\s*([A-E])\s*\)|([A-E])(?:[.、:](?![a-zA-Z])|\))|\[\s*([A-E])\s*\])',s,re.M)
    seq=''.join(''.join(t) for t in labels)
    minor=''.join(re.findall(r'(?:^|[\s{\\,;])\(?([a-e])\s*\)(?=\s|\}|\d)',s,re.M))
    if 'abcd' in minor:
        a.flag('option_cue','a/b/c/d labels')
    if 'ABC' in seq:
        a.flag('choice_list',seq[:24],certain='ABCD' in seq)
    elif re.search(r'(?<!\w)\(A\).{1,220}?\(B\).{1,220}?\(C\)',s,re.S):
        a.flag('option_cue','A/B/C markers')
    # A pair of numbered equations alone is not proof of a multipart prompt.
    for first,second in [('a','b'),('i','ii'),('1','2'),('一','二')]:
        def label(t):return r'(?:^|[\s;:。；：?？.])(?:\(\s*'+t+r'\s*\)|'+t+r'\))(?=\s|[^A-Za-z0-9]|[A-Z])'
        m=re.search(label(first)+r'(.{1,1700}?)'+label(second)+r'(.{1,})',s,re.S)
        if not m: continue
        asks=[bool(re.search(r'\b(?:find|calculate|compute|determine|what|how|prove|show|evaluate|give|solve|which|list|write)\b|[?？]|求|证明|若|试问',p,re.I)) for p in m.groups()]
        if all(asks) or (any(asks) and first in ('a','i','一')):
            a.flag('multi_part',first+'/'+second,certain=all(asks))
            break
    if len(re.findall(r'_{3,}|(?<!\\)\$\s*\\q?quad\s*\$|\\underline\{\s*\\q?quad\s*\}',q))>1:
        a.flag('multiple_blanks','at least two blank fields')
    if re.search(r'(?:\(\s*1\s*\)|（1）).{0,1800}?(?:\(\s*2\s*\)|（2）)',s,re.S) and re.search(r'\b(?:Find|Given|Calculate|Determine)\b|求|若|已知',s):
        if re.search(r'(?:^|[.;:?。；：？\n])\s*\(1\)\s*.{1,1800}?(?:^|[.;:?。；：？\n])\s*\(2\)',s,re.S|re.M):
            a.flag('numbered_parts','numbered sections')
    noquotes=re.sub(r'["“][^"”\n]{1,160}["”]','',q)
    if len(re.findall(r'[?？]+',noquotes))>1:
        a.flag('multiple_questions','more than one question mark')
    if re.search(r'(?im)(?:^|[.:;!?]\s+)\s*(?:find|calculate|compute|determine|evaluate)\b[^\n]{4,500}?[.?!;]\s+(?:find|also find|calculate|compute|determine|evaluate|what is|how many)\b',q):
        a.flag('multi_request','sequential requests')
    if re.search(r'(?i)\b(?:what (?:is|are) (?:all )?(?:the )?(?:possible )?(?:numbers|values)|find all (?:possible )?(?:numbers|values|solutions|pairs|integers))\b',q) and not re.search(r'(?i)\b(?:sum|product|difference|how many|number of|count|largest|smallest|maximum|minimum|remainder|report|enter|submit|give the|answer|the value of)\b',q):
        a.flag('possible_set','possible non-scalar request')
    if re.search(r'(?i)\b(?:separat(?:e|ed) (?:them |by )?(?:with |by )?(?:a |using )?commas?|comma.separated|give (?:all|both) (?:answers|solutions)|output (?:all|both))\b',q):
        a.flag('multi_request','list output')
    if re.search(r'(?i)\b(?:let.s (?:solve|analyze|translate|break down)|we (?:can |need to )?solve (?:the|this) problem|to solve this problem,|the proposed solution|the solution is as follows|the answer is therefore)\b',q):
        a.flag('worked_text','possible worked solution')
    if re.search(r'(?i)\\(?:boxed|fbox)\s*\{\s*-?\d+\s*\}',q):
        a.flag('filled_box','integer in box')
    problem=broken_tex(q)
    if problem:a.flag('tex_balance',problem)
    if re.search(r'求.{0,350}(?:并求|再求|且求|分别求|证明)|证明.{0,160}求|分别求出|求证[：:]|试证明|求(?:出)?所有|求出各|求出?全部',q,re.S):
        a.flag('possible_set','proof, multiple requests or set in Chinese')
    if re.search(r'\b(?:find|return|list|give|determine|calculate|what are|provide|submit|compute) (?:all (?:positive |possible |nonnegative |real |integer |ordered ){0,3}(?:solutions|pairs|triples|values|integers|roots|numbers|ways|sets|functions)|both (?:answers|solutions|values))\b',q,re.I):
        a.flag('possible_set','multiple values requested')
    if re.search(r'\b(?:choose|select) (?:one|two|all|which|from) (?:of )?(?:the |these |following |two |three |four |given )+(?:sub-?)?(?:questions?|choices?|options?|statements?|answers?)\b',q,re.I):
        a.flag('option_cue','choice of tasks')
    if re.search(r'\b(?:evaluate|compute|find|determine|calculate|give) .{2,240}?\band (?:also )?(?:compute|evaluate|determine|find|solve|give|prove|calculate)\b',q,re.S|re.I):
        # Preserve explicit conversion to one integer such as "find m+n".
        tail=re.split(r'\band (?:also )?(?:compute|evaluate|determine|find|solve|give|prove|calculate)\b',q,flags=re.I)[-1]
        if not re.search(r'(?:sum|product|difference|remainder|answer|value of|[a-z]\s*[+*]\s*[a-z])',tail,re.I):
            a.flag('multi_request','joined requests')
    if 'graphic_code' in a.reject or 'graphic_reference' in a.reject:
        a.review=[k for k in a.review if k!='graphic_cue']
        a.evidence.pop('graphic_cue',None)
    return a

