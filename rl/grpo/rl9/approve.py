from common import *
import re,sys
d=active()
if d is None or d.name!=sys.argv[1]: raise RuntimeError('wrong launch')
check_nodes(d)
assert not (RUN/'STOP').exists() and (RUN/'config.json').is_file()
assert '47 of 47 checks passed' in (HERE/'grpo-tests.log').read_text()
assert 'ALL PASSED' in (HERE/'rollout-tests.log').read_text()
assert (HERE/'tests.log').read_text().rstrip().endswith('OK')
assert (HERE/'train-test.log').read_text().count('smoke {')==4
for _ in range(60):
    if all((d/(s+'.ready')).exists() for s in ids()): break
    check_nodes(d)
    time.sleep(2)
hashes=set()
for slot in ids():
    logtext=(d/(slot+'.log')).read_text()
    hashes.add(re.search(r"bit-identical after reload \['([0-9a-f]+)'\]",logtext)[1])
    a=get(d/(slot+'.ready'))
    assert len(a['lp'])==len(a['ids']) and len(a['ids'])>0
    assert len(a['prompt'])==31
if len(hashes)!=1: raise RuntimeError('vLLM weights disagree')
check_nodes(d)
log('all 12 workers agree',hashes)
(d/'approved').touch()
