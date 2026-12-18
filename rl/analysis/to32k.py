import json,os,collections
C=32768
for b in ("rl_math","rl_code"):
    src=f"/mnt/shared/shuo/rl/passrate/qwen3.5-9b/{b}"; dst=f"/mnt/shared/shuo/rl/passrate32k/qwen3.5-9b/{b}"; os.makedirs(dst,exist_ok=True)
    cfg=json.load(open(src+"/config.json")); cfg["context_len"]=C; json.dump(cfg,open(dst+"/config.json","w"),indent=2)
    n=collections.Counter(); seen=set()
    with open(dst+"/samples.jsonl","w") as f:
        for l in open(src+"/samples.jsonl"):
            s=json.loads(l); k=(s["problem_id"],s["sample_idx"])
            if k in seen: n["dup"]+=1; continue
            seen.add(k)
            if s["finish_reason"]!="stop": n["other:"+str(s["finish_reason"])]+=1; continue
            if s["prompt_tokens"]+s["completion_tokens"]>C:
                s.update(finish_reason="length",content="",reasoning="",completion_tokens=C-s["prompt_tokens"],capped_posthoc=True); n["capped"]+=1
            else: n["kept"]+=1
            f.write(json.dumps(s)+"\n")
    print(b,dict(n))
