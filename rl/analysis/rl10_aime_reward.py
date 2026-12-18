"""Plot RL10 AIME and reward from completed records. Set CJK_FONT to a Chinese OTF/TTF."""
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm, patheffects as pe
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
RUN = OUT.parent/'grpo/runs/granite41-3b-RL10-math-grpo-mix11b-olmo7992-g8-p64-32k-3node-async-tis'
BASE = OUT/'rl10-aime-reward'
CAPS = {'32K':32768, '64K':65536, '131K':131072}
YEARS = ['aime25','aime26']
def read(path):
    return json.loads(path.read_text())

def evaluate(folder):
    correct = {y: Counter() for y in YEARS}
    for year in YEARS:
        q = folder/year
        meta = read(q/'summary.json')
        assert meta['complete'] and meta['num_scored']==150 and meta['request_error_frac']==0
        assert read(q/'config.json')['context_len']==131072
        def key(row): return row['problem_id'],row['sample_idx']
        with (q/'scores.jsonl').open() as f:
            passed = {key(s):s['passed'] for s in map(json.loads,f)}
        assert len(passed)==150 and set(Counter(k[0] for k in passed).values())=={5}
        with (q/'samples.jsonl').open() as f:
            for s in map(json.loads,f):
                ok = passed.pop(key(s))
                assert s['sample_idx'] in range(5) and s['finish_reason'] in ('stop','length')
                n = s['prompt_tokens'] + s['completion_tokens']
                for label,cap in CAPS.items():
                    correct[year][label] += int(ok and s['finish_reason']=='stop' and n<=cap)
        assert not passed and round(100*correct[year]['131K']/150,2)==meta['pass@1']
    return {label: sum(correct[y][label] for y in YEARS)/3 for label in CAPS} | {
        y+'_'+label: correct[y][label]/1.5 for y in YEARS for label in CAPS}

def collect():
    metrics = {}
    for path in (RUN/'rollouts').glob('step-*/metrics.json'):
        m = read(path)
        step = 1 + int(path.parent.name[5:])
        assert step==m['rl_step']
        total = m['rollout/groups_sampled']*8
        right = round(m['rollout/reward_mean']*total)
        finished = total-round(m['rollout/share_truncated']*total)
        assert abs(right/finished-m['rollout/reward_mean_finished'])<1e-8
        metrics[step] = dict(total=total,finished=finished,right=right)
    last = max(metrics)
    assert sorted(metrics)==list(range(1,last+1))
    rows = [dict(step=i) for i in range(last+1)]
    for i in range(1,last+1):
        row = rows[i]
        row.update(metrics[i])
        for width,suf in [(1,''),(5,'_5')]:
            if i<width: continue
            sums = Counter()
            for j in range(i-width+1,i+1): sums.update(metrics[j])
            row['reward'+suf] = 100*sums['right']/sums['total']
            row['finished_acc'+suf] = 100*sums['right']/sums['finished']
    for path in (RUN/'eval').glob('step-*/wandb_metrics.json'):
        i = int(path.parent.name[5:])
        if i<=last: rows[i].update(evaluate(path.parent))
    return rows

rows=collect()
last=rows[-1]
points=[r for r in rows if '131K' in r]
end=points[-1]
assert end['step']>=40
for r in points:print(r['step'],[round(r[k],3) for k in CAPS])
print('Latest',last)
fields=['step',*CAPS,*[y+'_'+k for y in YEARS for k in CAPS],'reward','finished_acc','reward_5','finished_acc_5','right','finished','total']
with BASE.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
    cw=csv.writer(f)
    cw.writerow([key+'_pct' if key not in ['step','right','total','finished'] else key for key in fields])
    for row in rows:
        cw.writerow([round(row[key],6) if key in row else '' for key in fields])

fontpath=os.getenv('CJK_FONT','/tmp/rl10_chart_NotoSansCJKsc-Regular.otf')
cn=fm.FontProperties(fname=fontpath) if Path(fontpath).is_file() else fm.FontProperties(family='Noto Sans CJK SC')
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False,'svg.fonttype':'path','lines.solid_capstyle':'round'})
ink='#112A40'; muted='#52687A'; rule='#D5E0E7'
palette={'32K':'#007E72','64K':'#CA591A','131K':'#315BB6','reward':'#12658F','finished_acc':'#7747A3'}
W,H=1320,1020
L,R=120,1095
limit=last['step']
fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor='#FFFFFF')
def txt(x,y,value,sz=14,color=ink,bold=False,ha='left',ch=False):
    kw={'fontproperties':cn} if ch else {}
    t=fig.text(x/W,1-y/H,value,ha=ha,va='center',fontsize=sz*.72,color=color,
               weight='bold' if bold else 'normal',**kw)
    if bold and ch:t.set_path_effects([pe.withStroke(linewidth=.55,foreground=color)])
    return t
def line(x1,y1,x2,y2,color,width=1):
    fig.add_artist(Line2D([x1/W,x2/W],[1-y1/H,1-y2/H],transform=fig.transFigure,
                          color=color,linewidth=width*.72))
def panel(top,bottom,low,high,ticks):
    ax=fig.add_axes([L/W,1-bottom/H,(R-L)/W,(bottom-top)/H])
    ax.set(xlim=(0,limit),ylim=(low,high))
    ax.axis('off')
    for y in ticks:
        yy=bottom-(y-low)/(high-low)*(bottom-top)
        txt(L-38,yy,f'{y}%',16,muted,ha='right')
        ax.axhline(y,color=rule,linewidth=.7,zorder=0)
    for n in range(0,limit+1,10):
        ax.axvline(n,color='#D4DFE6',linestyle=(0,(3,4)),linewidth=.75,zorder=0)
        txt(L+(R-L)*n/limit,bottom+23,str(n),16,muted,ha='center')
    return ax
txt(47,45,'RL10',19,'#006F65',True)
line(116,33,116,56,rule,2)
txt(134,45,'Granite 4.1 3B   /   GRPO',18,muted,True)
txt(1270,45,f"评测至 Step {end['step']}    ·    训练至 Step {limit}",18,muted,ha='right',ch=True)
txt(46,98,'不同上下文长度下的 AIME 准确率与训练奖励',35,ink,True,ch=True)
line(48,137,1270,137,rule,1.5)
txt(48,173,'01',17,muted,True)
txt(88,172,'AIME 2025 + 2026   /   Pass@1',22,ink,True)
txt(1120,173,'相较 Step 0',16,muted,ch=True)
ax=panel(209,481,45,69,[45,50,55,60,65])
for label,marker,offset in [('131K','o',15),('64K','s',-15),('32K','D',-15)]:
    color=palette[label]; xs=[r['step'] for r in points]; ys=[r[label] for r in points]
    ax.plot(xs,ys,c=color,lw=2.7,marker=marker,ms=7.4,mew=1.5,mec='white',clip_on=False)
    for x,y in zip(xs,ys):
        t=ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,offset),textcoords='offset points',ha='center',va='center',
                      color=color,fontsize=12.2,weight='bold',clip_on=False)
        t.set_path_effects([pe.withStroke(linewidth=3.1,foreground='white')])
    yp=481-(ys[-1]-45)/24*272
    txt(1120,yp,label,18,color,True)
    txt(1270,yp,f'{ys[-1]-ys[0]:+.1f} pp',17,color,True,ha='right')
line(48,538,1270,538,rule,1.5)
txt(48,573,'02',17,muted,True)
txt(88,572,'训练奖励',22,ink,True,ch=True)
line(290,574,334,574,'#ABC3D4',2)
txt(345,573,'逐步原值',16,muted,ch=True)
line(463,574,507,574,ink,4)
txt(520,573,'近 5 步加权均值',16,muted,ch=True)
txt(1120,573,f'Step {limit-4}–{limit}',16,muted,True)
ax=panel(611,858,30,85,[30,40,50,60,70,80])
for key,label in [('finished_acc','仅完成回答'),('reward','全部回答')]:
    c=palette[key]
    ax.plot(range(1,limit+1),[r[key] for r in rows[1:]],lw=1.3,alpha=.35,marker='o',ms=3.2,color=c)
    ax.plot(range(5,limit+1),[r[key+'_5'] for r in rows[5:]],lw=2.7,color=c)
    val=last[key+'_5']
    ax.plot([limit],[val],ls='none',marker='o',ms=7.5,mew=1.4,mec='white',c=c,clip_on=False)
    yp=858-(val-30)/55*247
    txt(1120,yp-14,label,17,c,True,ch=True)
    txt(1120,yp+15,f'{val:.1f}%',23,c,True)
txt((L+R)/2,911,'训练步数  /  Step',17,muted,ha='center',ch=True)
line(48,938,1270,938,rule,1.5)
txt(48,963,'每次评测共 60 题，每题 5 次。32K 和 64K 由 131K 回答回溯计算，含提示词，超长计错。pp 表示百分点。',16,muted,ch=True)
txt(48,992,'奖励按当步实际消耗的回答统计。全部回答中截断计零，仅完成回答中排除截断。5 步均值按对应回答数加权。',16,muted,ch=True)
fig.savefig(BASE.with_suffix('.png'),dpi=180)
buf=io.StringIO()
fig.savefig(buf,format='svg')
svg=buf.getvalue()
svg=svg[svg.index('<svg '):]
plt.close(fig)
page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RL10 · AIME 评测与训练奖励</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f7;color:#112a40;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:16px auto;background:white;border:1px solid #dce6ec}
#chart{position:relative;touch-action:pan-y;cursor:crosshair}
svg{width:100%;height:auto;display:block} #cursor{position:absolute;top:20.5%;height:63.6%;border-left:1px dashed #20394d;pointer-events:none;display:none}
#tip{position:absolute;z-index:1;background:#112a40;color:white;border-radius:8px;box-shadow:0 4px 22px #0a334122;min-width:212px;padding:12px 16px;font-size:14px;pointer-events:none;display:none}
#tip div{display:flex;justify-content:space-between;gap:14px}#tip strong{display:block;margin-bottom:6px}
section{margin:0 3.6%;padding:18px 0 26px;border-top:1px solid #d5e0e7}
nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}button{border:1px solid #c2d1d9;padding:5px 12px;border-radius:5px;background:white;color:#112a40;cursor:pointer}
button:hover{background:#edf5f9}button:disabled{opacity:.4;cursor:auto}input{flex:1;accent-color:#12658f;min-width:100px}
#selected{font-size:17px;font-weight:700;min-width:94px}#values{display:flex;gap:16px;justify-content:space-between;flex-wrap:wrap;margin:14px 0}
#values b{display:block;font-size:21px;color:#12658f;font-variant-numeric:tabular-nums}#values div{color:#52687a;font-size:14px}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:7px 10px;border-bottom:1px solid #dce6ed}td:first-child,th:first-child{text-align:left}
p{margin:10px 0 0;color:#52687a}tr:last-child{font-weight:700}#years{margin-top:15px}
@media(max-width:600px){main{margin:0}#tip{font-size:12px;min-width:0;padding:8px}nav{gap:5px}button{padding:5px 7px}section{padding-top:10px}#values{display:grid;grid-template-columns:1fr 1fr}table{font-size:13px}}
@media print{main{border:0;margin:0}section,#tip,#cursor{display:none!important}body{background:white}}
</style></head><body><main>
<div id="chart" aria-label="RL10 准确率与训练奖励趋势图">__SVG__<div id="cursor"></div><div id="tip"></div></div>
<section><nav><span id="selected"></span><button id="prev">上次评测</button><input id="scrub" aria-label="选择训练步数" type="range" min="0" step="1"><button id="next">下次评测</button></nav>
<div id="values"></div><div id="years"></div>
<p>在图上移动或点击，或用滑块按步查看。每 10 步评测一次，其他步数仅展示训练记录。此页为生成时的数据快照。</p>
</section></main>
<script>
const rows=__DATA__, end=rows.length-1, keys=['32K','64K','131K'];
const $=id=>document.getElementById(id), chart=$('chart'), tip=$('tip'), cursor=$('cursor'), scrub=$('scrub');
const fmt=x=>x==null?'—':x.toFixed(2)+'%';
const points=rows.filter(r=>r['32K']!=null).map(r=>r.step);
scrub.max=end;
let current;
function select(i,hover=false,py=0){
 current=Math.max(0,Math.min(end,Math.round(i)));
 const r=rows[current], x=(__LEFT__+(__RIGHT__-__LEFT__)*current/end)/__W__, ev=r['32K']!=null;
 scrub.value=current;
 $('selected').textContent='Step '+current;
 $('prev').disabled=current<=0;$('next').disabled=current>=points[points.length-1];
 const fields=[['整体奖励',r.reward],['整体奖励 · 近 5 步',r.reward_5],['完成回答奖励',r.finished_acc],['完成回答 · 近 5 步',r.finished_acc_5],['截断率',r.total?100*(1-r.finished/r.total):null]];
 $('values').innerHTML=fields.map(([name,val])=>'<div>'+name+'<b>'+fmt(val)+'</b></div>').join('');
 $('years').innerHTML=ev?'<table><thead><tr><th>Pass@1</th>'+keys.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+[['AIME 2025','aime25_'],['AIME 2026','aime26_'],['合并','']].map(([name,prefix])=>'<tr><td>'+name+'</td>'+keys.map(k=>'<td>'+fmt(r[prefix+k])+'</td>').join('')+'</tr>').join('')+'</tbody></table>':'<p>本步未评测 AIME。</p>';
 cursor.style.left=100*x+'%';cursor.style.display=hover?'block':'none';
 tip.style.display=hover?'block':'none';
 if(!hover)return;
 let lines=ev?keys.map(k=>[k+' pass@1',r[k]]):[];
 if(r.step)lines.push(fields[0],fields[2],fields[4]);
 tip.innerHTML='<strong>Step '+current+'</strong>'+lines.map(([n,v])=>'<div><span>'+n+'</span><b>'+fmt(v)+'</b></div>').join('');
 tip.style.left=Math.max(3,Math.min(chart.clientWidth-tip.offsetWidth-3,x*chart.clientWidth+(x<.56?14:-tip.offsetWidth-14)))+'px';
 tip.style.top=Math.max(3,Math.min(chart.clientHeight-tip.offsetHeight-3,py-tip.offsetHeight/2))+'px';
}
function point(e){
 const box=chart.getBoundingClientRect(), px=(e.clientX-box.left)/box.width*__W__, py=e.clientY-box.top;
 if(py<.19*box.height||py>.865*box.height){select(current);return}
 let n=(px-__LEFT__)*end/(__RIGHT__-__LEFT__);
 if(py<.51*box.height)n=points.reduce((a,b)=>Math.abs(n-a)<=Math.abs(n-b)?a:b);
 select(n,true,py);
}
chart.onpointermove=point;chart.onpointerdown=point;chart.onpointerleave=()=>select(current);
scrub.oninput=()=>select(Number(scrub.value));
$('prev').onclick=()=>select(points.filter(s=>s<current).pop()??0);
$('next').onclick=()=>select(points.find(s=>s>current)??current);
select(points[points.length-1]);
</script></body></html>"""
page = page.replace('__SVG__',svg).replace('__DATA__',json.dumps(rows))
page = page.replace('__LEFT__',str(L)).replace('__RIGHT__',str(R)).replace('__W__',str(W))
BASE.with_suffix('.html').write_text(page,encoding='utf-8')
