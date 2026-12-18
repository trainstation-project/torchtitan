"""Continuous batches for the four-attempt RL10 screen. One worker per GPU."""
import os
import select
import sys

from common import CONTEXT, SIZE, get, log, policy, put, Path, json, time
from screen_mix import inputs


def worker(path, rank):
    from engine import LLM, SamplingParams, prompt, verify, is_correct
    from vllm.sampling_params import RequestOutputKind

    cfg = get(path / 'config.json')
    rows = inputs(cfg)
    llm = LLM(model=str(policy(0)), dtype='bfloat16', max_model_len=CONTEXT,
              generation_config='vllm', gpu_memory_utilization=.84,
              max_num_seqs=cfg['concurrency'], enable_prefix_caching=False, seed=0,
              disable_log_stats=True, worker_extension_cls='validation_rpc.WeightsCheck')
    core = llm.llm_engine
    try:
        verify(llm, policy(0))
        tok = llm.get_tokenizer()
        log('verified Step 0, awaiting requests', rank)
        active = {}
        eof = False
        buf = b''
        steps = 0
        last = 0
        with (path / f'attempts-{rank}.jsonl').open('a', buffering=1) as out:
            while not eof or active:
                if not eof and (not active or steps % 64 == 0):
                    if select.select([0], [], [], 0 if active else None)[0]:
                        chunk = os.read(0, 65536)
                        if not chunk:
                            if buf:
                                raise ValueError('incomplete task')
                            eof = True
                        buf += chunk
                        while b'\n' in buf:
                            line, buf = buf.split(b'\n', 1)
                            i, slots = json.loads(line)
                            p = list(prompt(tok, rows[i]))
                            if not 0 < len(p) < CONTEXT:
                                raise ValueError('invalid prompt')
                            for j in slots:
                                seed = 9000000 + i * SIZE + j
                                params = SamplingParams(seed=seed, temperature=1., top_p=1.,
                                    top_k=-1, detokenize=False, max_tokens=CONTEXT-len(p),
                                    output_kind=RequestOutputKind.FINAL_ONLY)
                                active[str(seed)] = (i, j, p)
                                core.add_request(str(seed), dict(prompt_token_ids=p), params)
                if not active:
                    continue
                steps += 1
                for result in core.step():
                    i, j, p = active.pop(result.request_id)
                    row = rows[i]
                    x, = result.outputs
                    ids = x.token_ids
                    if (not result.finished or list(result.prompt_token_ids) != p or
                            not ids or len(ids)+len(p) > CONTEXT):
                        raise ValueError('invalid completion')
                    pred = None
                    reward = 0
                    if x.finish_reason == 'stop' and ids[-1] == 100257:
                        text = tok.decode(ids, skip_special_tokens=True)
                        body = text.split('<think>', 1)[-1].partition('</think>')[2]
                        try:
                            ok, pred = is_correct(body, row['answer'])
                            reward = int(ok)
                        except (ValueError, OverflowError):
                            pass
                    elif x.finish_reason != 'length' or len(ids)+len(p) != CONTEXT:
                        raise ValueError(('bad finish', x.finish_reason, len(p), len(ids)))
                    out.write(json.dumps(dict(index=i, slot=j, seed=int(result.request_id),
                        problem_id=row['id'], prompt_tokens=len(p), length=len(ids),
                        finish=x.finish_reason, reward=reward, prediction=pred))+'\n')
                if time.monotonic() - last >= 30:
                    last = time.monotonic()
                    put(path / f'worker-{rank}.json', dict(time=time.time(), steps=steps,
                        active=len(active), pid=os.getpid()))
        log('drained', rank, steps)
    finally:
        core.engine_core.shutdown()


if __name__ == '__main__':
    worker(Path(sys.argv[1]), int(sys.argv[2]))
