"""Build a self-contained interactive summary of loss_weighting.py. Run from rl/analysis."""
import json
from pathlib import Path
from html.parser import HTMLParser
from loss_weighting import R9, read

ROOT = Path(__file__).resolve().parent
data=json.loads((ROOT/'loss_weighting.json').read_text())
links=[('new_g4','新筛 1,301 题','Granite 3B 新起点 · 每题四采样 · 复用筛选回答'),
       ('rl9_120','RL9 前 120 步','RL9 · 每题 16 次 · 第 1 至 120 步'),
       ('rl9_91_120','RL9 第 91–120 步','RL9 · 每题 16 次 · 第 91 至 120 步')]

def aime():
    ns=[]
    for step in [90,100,110,120]:
        for y in ('25','26'):
            folder=R9/'eval'/f'step-{step}/aime{y}'
            scores={(r['problem_id'],r['sample_idx']):r['passed'] for r in read(folder/'scores.jsonl')}
            assert len(scores)==150
            for x in read(folder/'samples.jsonl'):
                ns.append((x['completion_tokens'],scores.pop((x['problem_id'],x['sample_idx']))))
            assert not scores
    return [(sum(p for n,p in ns if lo<n<=hi),sum(lo<n<=hi for n,p in ns)) for lo,hi in [(0,4096),(32768,65536)]]

def pane(key,label,desc):
    d=data[key]
    z=d.get('mean_step',d)
    intro=f'{desc} · {d["responses"]:,} 条完整回答'
    if key!='new_g4':
        intro+=' · 按步等权'
    else:
        intro+=' · 全池合计'
    body=[f'<section class="panel {key}"><p>{intro}</p>']
    for title,col in [('不超过 4K','short'),('4K 至 32K','medium'),('超过 32K','long')]:
        body.append(f'<div class="item"><h3>{title}</h3>')
        for mode,name in [('count','回答条数'),('token','Token mean'),('seq','Seq mean')]:
            a=z[mode]
            v=a[col] if col!='medium' else 100-a['long']-a['short']
            body.append(f'<div class="row"><div>{name}</div><div class="track"><div class="bar {mode}" style="width:{v:.5f}%"></div></div><b>{v:.1f}%</b></div>')
        body.append('</div>')
    body.append(f'<p>在所有权重中，答对的回答占 <strong>{z["token"]["pos"]:.1f}%</strong>（Token mean）和 <strong>{z["seq"]["pos"]:.1f}%</strong>（Seq mean）。</p>')
    body.append(f'<p>在 {d["clean_prompts"]:,} 个无截断题组中，有 {d["clean_pos_twice_count"]+d["clean_neg_twice_count"]} 组的正确和错误回答平均长度相差超过两倍。此时 Token mean 给更长一侧超过 2/3 的绝对权重。Seq mean 将两侧各分一半。</p></section>')
    return ''.join(body)

html="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Granite · 数学 RL 的 loss 权重</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#172d39;font:15px/1.65 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{margin:auto;max-width:760px;padding:30px 20px 60px}header{font-size:12px;letter-spacing:1.6px;color:#006761;font-weight:700}h1{font-size:clamp(22px,4vw,29px);margin:6px 0}p{margin:8px 0 16px;color:#3a5261}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:25px}input{position:absolute;opacity:0}label{background:#dde7eb;cursor:pointer;padding:8px 12px;border-radius:6px;font-weight:600;font-size:14px}
input:checked+label{background:#153e53;color:white}input:focus-visible+label{outline:3px solid #df9b20}
.panel{display:none;background:white;border:1px solid #dae4ea;padding:12px 20px 0;margin-top:8px;border-radius:12px;width:100%}
#new_g4:checked~.new_g4,#rl9_120:checked~.rl9_120,#rl9_91_120:checked~.rl9_91_120{display:block}
.item{border-top:1px solid #deeaee;padding:10px 0 14px}h3{margin:0 0 6px;font-size:15px}
.row{display:grid;grid-template-columns:105px 1fr 52px;align-items:center;gap:8px;font-size:14px;font-variant-numeric:tabular-nums}
.row b{text-align:right}.track{background:#edf2f4;height:12px;border-radius:3px}.bar{border-radius:3px;height:100%}.count{background:#93a6b0}.token{background:#007f78}.seq{background:#7354ba}
details{margin:16px 0;font-size:14px}summary{font-weight:bold;cursor:pointer}footer{font-size:12px;color:#56707d}
@media(max-width:510px){main{padding:15px 10px}label{font-size:12px;padding:8px}.panel{padding:8px 12px}.row{grid-template-columns:90px 1fr 48px}}
</style><main><header>GRANITE 3B &nbsp; / &nbsp; MATH RL &nbsp; / &nbsp; 64K</header>
<h1>回答长度如何改变 loss 权重</h1>
<p>灰条是各长度段在完整回答中的数量占比。两种颜色分别显示 Token mean 和 Seq mean 分给该长度段的绝对系数占比。切换题集可查看不同阶段。</p><div class="tabs">"""
for i,(k,label,_) in enumerate(links):
    html+=f'<input type="radio" name="cohort" id="{k}" {"checked" if i==0 else ""}><label for="{k}">{label}</label>'
for link in links:
    html+=pane(*link)
short,long=aime()
html+=f"""</div><details open><summary>这些权重和 AIME 有什么关系？</summary>
<p>RL9 的第 90、100、110、120 步，AIME 2025 和 2026 共 1,200 条回答中，长度不超过 4,096 的答对 {short[0]}/{short[1]}，长度超过 32,768 且不超过 65,536 的答对 {long[0]}/{long[1]}。这些是旧模型 131K 评测中按实际生成长度分组的结果，题目难度也有差异。没有实验证明改变长度会导致分数变化。</p></details>
<details><summary>计算方法和局限</summary><p>以每条完整回答的长度 L 和标准化优势 A 计算。Token mean 按 L × |A| 分配相对权重，Seq mean 按 |A| 分配。将各长度段的绝对系数和除以全部绝对系数和。截断记 0 参与组内标准化，随后屏蔽。这里只比较归一化，未加入逐 token TIS 修正或模型梯度。权重无法直接预测得分和实际参数更新。</p>
<p>新模型的四采样参与过选题，仅用于诊断。独立的 G16 训练还需要实测。1K 为 1,024 个 token，4K 至 32K 区间含上限、不含下限。</p></details>
<footer>数据取自训练批次记录、四采样筛选与 AIME 评测。详见 loss_weighting.py 和 loss_weighting.json。</footer></main></html>"""
p=HTMLParser()
p.feed(html)
p.close()
assert html.count('class="row"')==27 and html.count('type="radio"')==3
assert short==(88,89) and long==(155,354)
(ROOT/'loss_weighting.html').write_text(html)
print('AIME',short,long,'HTML bytes',len(html.encode()))

