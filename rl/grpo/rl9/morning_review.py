"""Read completed RL9 evaluations and compare paired AIME questions on the shared volume."""
from common import RUN, ROOT, G, active, check_nodes, get, atomic
from datetime import datetime, timezone, timedelta
from collections import Counter
import json, random, sys, time

tz = timezone(timedelta(hours=8))
target = datetime(2026,12,16,9,tzinfo=tz)
out = ROOT / 'RL9_REVIEW_2026-12-16.md'

def result(path):
    wins = Counter()
    cut = tokens = 0
    caps = [0, 0, 0]
    for y in ('aime25','aime26'):
        folder = path/y
        summary = get(folder/'summary.json')
        if not summary['complete'] or summary['num_scored']!=150 or summary['request_error_frac']:
            raise ValueError('评测未完成或有请求错误')
        def key(r): return r['problem_id'], r['sample_idx']
        scores = {key(r):r['passed'] for r in map(json.loads,(folder/'scores.jsonl').open())}
        if len(scores)!=150 or set(Counter(x[0] for x in scores).values())!={5}:
            raise ValueError('样本数异常')
        for r in map(json.loads,(folder/'samples.jsonl').open()):
            val = int(scores.pop(key(r)))
            wins[y,r['problem_id']] += val
            length = r['completion_tokens']
            cut += r['finish_reason']=='length'
            tokens += length
            for i,n in enumerate((32768,65536,98304)):
                caps[i] += val * (length<=n)
        if scores: raise ValueError('样本与得分不一致')
    return wins,caps,cut,tokens

def delta(a,b):
    if set(a)!=set(b): return '题号不一致，无法配对'
    diff = [a[k]-b[k] for k in sorted(a)]
    rng = random.Random(42)
    bs=sorted(sum(rng.choices(diff,k=60))/3 for _ in range(20000))
    verdict='变化方向尚不确定' if bs[500]<=0<=bs[19499] else ('本次分数较高' if bs[500]>0 else '本次分数较低')
    return f'{sum(diff)/3:+.2f} 个百分点，95% 区间 [{bs[500]:+.2f}, {bs[19499]:+.2f}]，{verdict}。'

def report():
    now=datetime.now(tz)
    s=['# RL9 早间评测对比','',f'统计时间为 {now:%Y-%m-%d %H:%M}（UTC+8）。']
    saved=int((RUN/'state/LATEST').read_text())
    launch=active()
    status='未发现有效的控制进程心跳'
    n=saved
    if launch:
        n=get(launch/'start.json')['step']
        while (launch/f'trained-{n+1}').exists(): n+=1
        try:
            check_nodes(launch)
            status='两台节点心跳正常'
        except Exception as e: status=f'节点异常，需检查日志（{e}）'
    if (RUN/'STOP').exists(): status+='，存在暂停标记'
    s.extend([f'{status}。已确认完成 {n} 步，可从第 {saved} 步恢复。',''])
    old=next((G/'runs').glob('granite41-3b-RL8-*'))
    rows={}
    pending=[]
    for root,label in [(RUN,'RL9'),(old,'RL8')]:
        for p in (root/'eval').glob('step-*'):
            if not p.name[5:].isdigit(): continue
            i=int(p.name[5:])
            if label=='RL8' and (i==0 or ('RL9',i) not in rows):continue
            try: rows[label,i]=result(p)
            except (OSError,ValueError,KeyError): pending.append(f'{label} Step {i}')
    i=max(k for name,k in rows if name=='RL9')
    a=rows['RL9',i][0]
    s.extend([f'最新完整评测为 **Step {i}**，131K pass@1 为 **{sum(a.values())/3:.1f}%**。',''])
    if i:
        s.append('- 相比 MB3，'+delta(a,rows['RL9',0][0]))
        if ('RL8',i) in rows: s.append('- 相比同步数 RL8，'+delta(a,rows['RL8',i][0]))
    if i<=10:s.append('- 尚无 Step 10 之后的完整评测。')
    if pending:s.append('- 以下评测尚未通过完整性检查，未纳入比较。'+'、'.join(pending))
    s+=['','| 模型 | 32K | 64K | 96K | 131K | pass@5 | 截断数 | 平均生成 tokens |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,j in sorted(rows,key=lambda k:(k[1],k[0])):
        w,c,cut,tok=rows[name,j]
        label=f'{name} Step {j}' if j else 'MB3'
        vals=' | '.join(f'{v/3:.1f}%' for v in c+[sum(w.values())])
        s.append(f'| {label} | {vals} | {sum(v>0 for v in w.values())/60:.1%} | {cut}/300 | {tok/300:,.0f} |')
    s+=['','AIME 2025、2026 共 60 题，每题 5 次。前四列均为 pass@1，短预算按 131K 样本的回答长度回算。差值区间按题配对重采样 20,000 次，未校正多次评测。报告仅用于观察，不自动调整训练。']
    atomic(out,'\n'.join(s)+'\n')
    print(now, out,flush=True)

if __name__=='__main__':
    if '--morning' in sys.argv:
        print('Next review',target,flush=True)
        time.sleep(max(0,target.timestamp()-time.time()))
    report()
