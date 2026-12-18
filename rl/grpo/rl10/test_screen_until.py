import json
import random
import tempfile
import unittest
from pathlib import Path

from screen_until import Results, consume, jsonl, SIZE, CONTEXT


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=str(i), question=f'q{i}', answer='1', source='test') for i in range(8)]
        self.results = Results(self.rows, 3, 'test')

    def group(self, i, n, cuts=0):
        return [dict(index=i, problem_id=str(i), slot=j, seed=9000000+i*SIZE+j, reward=int(j<n),
                     finish='length' if j>=4-cuts else 'stop', prediction=None,
                     length=CONTEXT-10 if j>=4-cuts else 20, prompt_tokens=10) for j in range(4)]

    def test_prefix_and_overrun(self):
        r = self.results
        for i, n in [(5,2),(3,2),(1,1),(4,3),(2,4)]:
            for a in self.group(i,n,3 if i==1 else 0):
                r.add(a)
        self.assertEqual(r.selected, [])
        for a in self.group(0,0):
            r.add(a)
        self.assertEqual([row['id'] for row in r.selected], ['1','3','4'])
        self.assertEqual(r.hist,[1,1,1,1,1])
        self.assertEqual(r.stats.count['contrast'],2)
        self.assertEqual(r.stats.count['mixed'],3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            r.finish(p)
            self.assertEqual((p/'selected.jsonl').read_text(), jsonl(r.selected))
            self.assertEqual(len((p/'outcomes.jsonl').read_text().splitlines()),6)
            self.assertEqual(json.loads((p/'DONE.json').read_text())['prefix'],5)

    def test_resume(self):
        data = [a for i in range(8) for a in self.group(i, i%5)]
        random.Random(17).shuffle(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'attempts-0.jsonl'
            path.write_text(jsonl(data[:19])+'{"broken"')
            with path.open('rb+') as f:
                consume(f,self.results,True)
            self.assertEqual(self.results.attempts,19)
            self.assertEqual(path.read_text(),jsonl(data[:19]))
            self.assertEqual(next(Path(tmp).glob('*.partial-*')).read_text(),'{"broken"')
            for a in data[19:]:
                self.results.add(a)
            self.assertEqual(self.results.selected,self.rows[1:4])

    def test_reject_duplicate_and_invalid(self):
        a=self.group(0,1)[0]
        for key,val in [('finish','length'),('problem_id','x'),('slot',4),('reward',2),('seed',42)]:
            with self.assertRaises(ValueError):
                self.results.add(dict(a,**{key:val}))
        self.results.add(a)
        with self.assertRaises(ValueError):
            self.results.add(a)

    def test_exhaustion(self):
        for i in range(8):
            for a in self.group(i,0):
                self.results.add(a)
        with tempfile.TemporaryDirectory() as tmp:
            self.results.finish(Path(tmp))
            self.assertEqual((Path(tmp)/'selected.jsonl').stat().st_size,0)


if __name__ == '__main__':
    unittest.main()
