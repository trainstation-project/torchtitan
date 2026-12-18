import json,collections
from benchmarks.aime import is_correct
R={};src={}
for l in open("/mnt/shared/shuo/rl/math_order.jsonl"):
    r=json.loads(l); R[r["id"]]=str(r["answer"]); src[r["id"]]=r["source"]
ok=collections.defaultdict(list); rows=[]
for l in open("/mnt/shared/shuo/rl/passrate/qwen3.5-9b/rl_math/samples.jsonl"):
    s=json.loads(l)
    try: c=is_correct(s["content"] or "", R[s["problem_id"]])[0]
    except Exception: c=False
    ok[s["problem_id"]].append(c); rows.append((s["completion_tokens"],c,s["latency_s"],s["problem_id"]))
print("problems",len(ok),"samples",len(rows),"acc",round(sum(r[1] for r in rows)/len(rows),3))
by=collections.defaultdict(collections.Counter)
for k,v in ok.items():
    g=src[k].split("/")[0] if src[k].startswith("cascade") else src[k]
    n=sum(v); b="0" if n==0 else ("4" if n==4 else "1-3")
    by[g][b]+=1; by["ALL"][b]+=1
for s,c in by.items():
    t=sum(c.values()); print(f"{s:50s} n={t:4d} 0:{c['0']/t:.0%} 1-3:{c['1-3']/t:.0%} 4:{c['4']/t:.0%}")
rows.sort(); T=sum(r[0] for r in rows)
print("tokens total",T,"mean",T//len(rows),"median",rows[len(rows)//2][0],"p90",rows[int(.9*len(rows))][0],"p99",rows[int(.99*len(rows))][0])
base=sum(1 for v in ok.values() if sum(v)>0)
for cap in (16384,32768,49152,65536):
    over=[r for r in rows if r[0]>cap]; tk=sum(min(r[0],cap) for r in rows)
    kept=collections.Counter(r[3] for r in rows if r[1] and r[0]<=cap)
    print("cap",cap,"over",len(over),"correct among over",sum(r[1] for r in over),"token share",round(tk/T,2),"problems kept",len(kept),"vs",base)
lat=sorted(r[2] for r in rows); print("latency min p50/p90/p99/max:",[round(lat[int(q*len(lat))-1]/60) for q in (.5,.9,.99,1)])
