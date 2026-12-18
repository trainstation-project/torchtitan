import unittest
from prompt_format import cleaned, messages, INSTRUCTION
from matching import Benchmarks, deduplicate
from rules import Audit, detect, tokens, broken_tex

class PromptTests(unittest.TestCase):
    def test_wrapper(self):
        q=r'If $a/b$ is in lowest terms, find $a+b$.'
        p=r'Solve the following math problem. Make sure to put the answer (and only answer) inside \boxed{}.'
        out,changes=cleaned(p+'\n\n'+q+'\n'+INSTRUCTION)
        self.assertEqual(out,q)
        self.assertEqual(len(changes),2)
        self.assertEqual(cleaned(out),(q,[]))
        self.assertEqual(messages(out),[dict(role='user',content=q+'\n'+INSTRUCTION)])

    def test_math_not_style(self):
        for q in [r'Write the answer in degrees.',r'Give your answer as an integer from 1 to 7.',
                  r'The answer is in the form \frac{m}{n}. Please provide the value of m + n.',
                  r'Find the remainder modulo 1000.',r'Round the result to the nearest integer.']:
            self.assertEqual(cleaned(q),(q,[]))

    def test_conflicts(self):
        for q in [INSTRUCTION,r'Find $x$. Output only the answer.',r'$A+\boxed{}=3$.',r'<|start_of_role|>system']:
            with self.assertRaises(ValueError): messages(q)

    def test_tex(self):
        self.assertFalse(broken_tex(r'$\left\{\begin{array}{l}x=1\\y=2\end{array}\right.$'))
        self.assertFalse(broken_tex(r'If \(a=\frac{2}{3}\), find \(3a\).'))
        self.assertTrue(broken_tex(r'Given $x_{ab$'))
        self.assertTrue(broken_tex(r'\begin{cases}x\end{array}'))
        self.assertIn('invalid_text',detect('Write \x0crac{1}{2}').reject)

    def test_types(self):
        for q in ['[asy]draw();[/asy]',r'\begin{tikzpicture}',r'As shown in the figure, one angle is unknown.']:
            self.assertEqual(detect(q).status,'reject')
        self.assertEqual(detect(r'Find $x$? (A) 1 (B) 2 (C) 3 (D) 4').status,'reject')
        self.assertEqual(detect('True or false? Every group is finite.').status,'reject')
        self.assertEqual(detect('(a) Find x. (b) Compute y.').status,'reject')
        self.assertEqual(detect('Given f(a)=1, f(b)=2, f(c)=3, find f(d).').status,'keep')
        self.assertEqual(detect('Find the area of a figure bounded by the three lines.').status,'keep')
        self.assertEqual(detect('Let A be a subset of a set of five elements. Answer: 38').status,'reject')
        self.assertEqual(detect('Which of the following has the largest area?').status,'review')

    def test_ambiguous_answer(self):
        self.assertIn('possible_set',detect('求所有的 x，使得序列收敛，并求出该极限。').review)
        self.assertIn('possible_set',detect('Determine all integer values of x.').review)
        self.assertEqual(detect('The equation has two roots. Find the sum of the roots.').status,'keep')
        self.assertEqual(detect('Find m/n in lowest terms and compute m+n.').status,'keep')
        self.assertIn('multiple_blanks',detect('Find x=_____ and y=_____').review)
        self.assertIn('solved_or_key',detect('How many?'+chr(10)+'Answer: There are four.').reject)

    def test_signed_math(self):
        self.assertEqual(tokens('13. What is $x − 1$?'),tokens(r'What is \(x-1\)?'))
        for a,b in [('a+b','a-b'),('x^2','x_2'),('x','X'),('a/b','ab'),('12','1.2'),('a=1','a<1'),('比甲多3','比甲少3')]:
            self.assertNotEqual(tokens(a),tokens(b))
    def test_conflict_and_sft(self):
        rows=[dict(id=str(i),answer=str(a),question=q) for i,(q,a) in enumerate(
            [(r'Find $x+1$',1),('Find x+1',2),('Find x-1',3),('Compute X+1',4),(r'Compute $X+1$',4)])]
        records={r['id']:Audit() for r in rows}
        deduplicate(rows,records,[('sft','Find x-1')])
        self.assertEqual([a.status for a in records.values()],['review','review','reject','keep','reject'])
    def test_eval(self):
        q='One two three four five six seven eight nine ten eleven twelve.'
        m=Benchmarks([dict(question=q,benchmark='test',ref='1')])
        a=Audit()
        m.compare(q,tokens(q),a)
        self.assertEqual(a.status,'reject')
        p='A story containing one two three four five six seven eight and then stops.'
        a=Audit()
        m.compare(p,tokens(p),a)
        self.assertEqual(a.evidence['eval_overlap']['test/1'][:2],[1,5])
        self.assertEqual(a.status,'review')

if __name__=='__main__':
    unittest.main()

