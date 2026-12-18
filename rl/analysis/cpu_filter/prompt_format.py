"""One AIME instruction per chat message. Training consumes bare questions."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
TRAIN_AIME = ROOT/'eval_pr/torchtitan-sft/post_train_eval/reasoning/benchmarks/aime.py'
EVAL_AIME = ROOT/'torchtitan/eval/single-turn-reasoning/reasoning_eval/benchmarks.py'


def instruction(path):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and any(getattr(t,'id',None)=='MATH_INSTRUCTION' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing MATH_INSTRUCTION in '+str(path))


INSTRUCTION = instruction(EVAL_AIME)
if instruction(TRAIN_AIME)!=INSTRUCTION or INSTRUCTION.count(r'\boxed{}')!=1:
    raise RuntimeError('Training and evaluation disagree on the expected answer format')


# Only literal, standalone source prompts may be removed. Do not shorten
# instructions specifying a unit, rounding, a modulus, a+b, etc.
WRAPPERS = {INSTRUCTION} | set(r"""Please enclose your answer in \boxed{}.
Remember to put your final answer inside \boxed{}.
Your final answer should be in \boxed{}.
You need to solve a math problem. Express the answer inside \boxed{}.
Don't forget to put your answer in \boxed{}.
Make sure to use \boxed{} for your answer.
Read the problem below and solve it. Give your answer inside \boxed{}.
Below is a math problem. Solve it and put the final answer in \boxed{}.
Solve the problem shown below. Express your answer using \boxed{}.
Solve this problem. Enclose your final answer in \boxed{}.
Carefully solve the following problem and write your answer inside \boxed{}.
Solve the following and give your answer in \boxed{}.
Here is a math problem for you to solve. Present your final answer in \boxed{}.
Solve the given math problem. Make sure your answer is inside \boxed{}.
Please solve this math problem. Put your final answer inside \boxed{}.
Give the answer in \boxed{} format.
Solve the following math problem. Make sure to put the answer (and only answer) inside \boxed{}.
Express your answer in \boxed{}.
Provide just the answer inside \boxed{}.
Put your final answer inside \boxed{}.
Express the answer using \boxed{}.
Present your answer inside \boxed{}.
In your answer, provide only the number without units of measurement!
In your answer, provide only the number without units of measurement! #
In the answer, indicate only the number without units of measurement!
In your answer, indicate only the number without units of measurement!
让我们一步一步地思考。请以“Answer: \boxed{<final_answer>}”的格式输出最终答案。如果是选择题，请按顺序输出正确的选项，不带任何标点或空格。对于其他类型的问题，请只输出最终答案的数值。""".splitlines())
START=re.compile(r'^(?:'+'|'.join(map(re.escape,sorted(WRAPPERS)))+r')(?=\s|$)',re.I)
END=re.compile(r'(?:^|(?<=\n)|(?<=[.!?。？！]\s))(?:'+'|'.join(map(re.escape,sorted(WRAPPERS)))+r')$',re.I)
# Preserve all mathematical qualifiers even when a question explicitly asks for a number.
GENERIC=re.compile(r'(?:^|(?<=\n)|(?<=[.!?]\s))(?:(?:please )?(?:write|provide|give|enter|return) (?:your|the) (?:final )?answer as (?:an integer|a number(?: without (?:specifying|indicating) the unit)?)[.!])$',re.I)
RESIDUE=re.compile(
    r'\\(?:boxed|fbox|framebox)\b|<[/]?(?:answer|final_answer|think|solution)>|<\|[^>\n]{1,45}\|>|'
    r'\b(?:provide|enter|respond|give|write|indicate|output|return|submit|print|include) (?:with )?(?:only|just) (?:the |your |a |an )?(?:final )?(?:answer|integer|number)\b|'
    r'(?:answer|respond|output|write) (?:without (?:showing )?(?:reasoning|explanation)|in (?:a )?(?:JSON|XML|code block))|'
    r'(?:do not|don.t) (?:show|provide|include|give|explain) (?:your |the |any )?(?:reasoning|explanation|work|solution|steps)|'
    r'(?:answer|result|response) (?:should|must) (?:only |just )?(?:consist of|contain only)|'
    r'answer (?:only|inside a box)[.!]|no explanation (?:required|needed)|without (?:showing )?(?:your )?(?:reasoning|explanation)|'
    r'^\s*(?:let.s (?:solve|translate|analyze|break down).{0,100}step.by.step|#+\s*step.by.step solution)|'
    r'(?:只输出|仅输出|只给出|无需写出解题过程|输出最终答案|逐步思考|请按.*格式输出)',re.I|re.M)


def cleaned(q):
    original=q
    removed=[]
    while True:
        m=START.search(q) or END.search(q) or GENERIC.search(q)
        if not m:break
        removed.append(m.group())
        q=(q[:m.start()]+q[m.end():]).strip()
    if not q:return original,[]
    return q,removed


def messages(q):
    if not q.strip() or q!=q.strip() or RESIDUE.search(q) or INSTRUCTION in q:
        raise ValueError('Review conflicting instructions before formatting')
    return [{'role':'user','content':q+'\n'+INSTRUCTION}]

