"""CPU tests. All writes go to a temporary directory."""
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
from types import SimpleNamespace
import eval_shard as e
import eval_switch as sw
from recipe import ROLES, ids, put, get, RUN


class ThreeNode(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)

    def test_shards_coverage(self):
        for year in e.YEARS:
            problems=e.cli.load_problems(year,None)
            shards=[e.subset(problems,r) for r in ROLES]
            self.assertEqual([10,10,10],list(map(len,shards)))
            self.assertEqual({p.problem_id for p in problems},
                             {p.problem_id for rows in shards for p in rows})
        args=e.server_args(20)
        self.assertEqual(args[args.index('--data-parallel-size')+1],'8')
        self.assertEqual(args[args.index('--max-model-len')+1],'131072')
        self.assertEqual(args[args.index('--reasoning-parser')+1],'deepseek_r1')

    def test_replay_official_scores(self):
        source=RUN/'eval/step-10'
        for year in e.YEARS:
            self.assertEqual(e.config(10,year),get(source/year/'config.json'))
            problems=e.cli.load_problems(year,None)
            rows=e.read_rows(source/year/'samples.jsonl',problems)
            for role in ROLES:
                pids={p.problem_id for p in e.subset(problems,role)}
                subset=[r for r in rows if r['problem_id'] in pids]
                self.assertEqual(len(subset),50)
                e.write_rows(self.d/'shards'/role/year/'samples.jsonl',subset)
        e.merge(self.d,10)
        subprocess.run([str(sw.PY),str(sw.ROOT/'sft/log_eval_wandb.py'),str(self.d),
                        '10',RUN.name],env=dict(os.environ,NO_WANDB='1'),check=True)
        self.assertEqual(get(self.d/'wandb_metrics.json'),get(source/'wandb_metrics.json'))
        for year in e.YEARS:
            self.assertEqual(get(source/year/'summary.json'),get(self.d/year/'summary.json'))
            def scored(path):
                return {(r['problem_id'],r['sample_idx']):r['passed'] for r in
                        map(json.loads,(path/year/'scores.jsonl').read_text().splitlines())}
            self.assertEqual(scored(source),scored(self.d))

    def test_corruption_and_recovery(self):
        problems=e.cli.load_problems('aime25',None)
        path=self.d/'samples.jsonl'
        a=e.read_rows(RUN/'eval/step-10/aime25/samples.jsonl',problems)[0]
        e.write_rows(path,[a])
        with path.open('a') as f: f.write('{"partial"')
        self.assertEqual(e.read_rows(path,problems,complete=False),[a])
        for bad in [a,dict(a,seed=12),dict(a,prompt=[]),dict(a,finish_reason='request_error')]:
            e.write_rows(path,[a,bad])
            with self.assertRaises(ValueError): e.read_rows(path,problems)
        e.write_rows(path,[a])
        with self.assertRaises(ValueError): e.read_rows(path,problems)

    def test_slot_ticket_resume(self):
        phase=self.d/'eval-20'
        phase.mkdir()
        put(self.d/'start.json',dict(step=12))
        put(phase/'request.json',dict(step=20,probe=False))
        put(self.d/'eval-request.json',dict(step=20,probe=False))
        put(phase/'remote0.cursor',dict(ticket=47))
        calls=[]
        def process(args,**kwargs):
            calls.append(args)
            if args[-1]=='remote':
                self.assertEqual(get(phase/'remote0.released')['ticket'],47)
                (phase/'resume').touch()
        (phase/'start').touch()
        with patch.object(sw,'active',side_effect=[self.d,self.d,self.d,None]), \
             patch.object(sw,'check_nodes'),patch.object(sw.subprocess,'run',side_effect=process):
            sw.supervise_slot(self.d,'remote0')
        self.assertEqual(calls[0][-3:],['12','0','-'])
        self.assertEqual(calls[1][-2:],['eval-20','remote'])
        self.assertEqual(calls[2][-3:],['20','47','eval-20'])

    def test_round_trip(self):
        q=SimpleNamespace(ticket={s:i for i,s in enumerate(ids())},
                          pending={'local0':({'serial':3},0)})
        (self.d/'3.result').touch()
        phase=self.d/'probe-12'
        def simulate(d,condition,timeout,description):
            if description=='GPU release':
                self.assertEqual(sw.requested(d),phase)
                for s in ids(): put(phase/(s+'.released'),dict(ticket=q.ticket[s]))
            elif description=='three-node AIME':
                self.assertTrue((phase/'start').exists())
                for r in ROLES: put(phase/(r+'.done'),dict(step=12))
            elif description=='sampler restore':
                self.assertIsNone(sw.requested(d))
                for s in ids():
                    put(phase/(s+'.restored'),dict(ticket=q.ticket[s],version=12))
                    put(d/(s+'.ready'),dict(version=12))
            self.assertTrue(condition(),description)
        with patch.object(sw,'check_nodes'),patch.object(sw,'wait_for',side_effect=simulate),patch.object(sw,'policy',return_value=self.d):
            (self.d/'model.safetensors').touch()
            sw.evaluate_distributed(self.d,12,q,probe=True)
            self.assertTrue((phase/'resume').is_file())
            self.assertEqual(q.pending['local0'][0]['serial'],3)


if __name__=='__main__': unittest.main()
