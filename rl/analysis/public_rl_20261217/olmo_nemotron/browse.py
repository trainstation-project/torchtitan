"""Build an offline question browser from this workspace's existing Granite measurements."""
import csv
from collections import Counter
from html import escape
from html.parser import HTMLParser
from itertools import islice
from inspect_sources import OUT, ANSWERS, BAND, CASCADE, P, N, load, save, save_csv


def fmt(x):
    return escape(str(x), quote=True)


def options(name, labels):
    code = []
    for i,(value, title) in enumerate(labels):
        sel = ' checked' if i==0 else ''
        code.append(f'<input id="{value}" type="radio" name="{name}"{sel}><label for="{value}">{title}</label>')
    return ''.join(code)


def main():
    selected = []
    questions = {q['id']:q for q in load(P/'cpu_filter/v1/keep.jsonl')}
    outcomes = {r['problem_id']:r for r in islice(load(ANSWERS),N)}
    cards = []
    matrix = Counter()
    for row in csv.DictReader((OUT/'measured.csv').open()):
        tags = set(row['public_matches'].split('|'))
        o,c = BAND in tags, CASCADE in tags
        if row['priority'] != '1' or not (o or c):
            continue
        key = row['id']
        q = questions[key]
        a = outcomes[key]
        assert int(row['hits']) == a['correct32'] == sum(a['rewards'])
        hits = a['correct32']
        matrix[o,c,hits]+=1
        label = ('OLMo + Cascade' if c else 'OLMo') if o else 'Cascade'
        selected.append(dict(id=key, olmo_band=int(o), cascade=int(c), correct32=hits,
                             olmo_hits_8=row['olmo_correct_out_of_8'], public_matches=row['public_matches']))
        badge = ' '.join(x for x,b in [('o',o),('c',c),('b',o and c)] if b)
        attempts = []
        for j,(y,p,f,n) in enumerate(zip(a['rewards'],a['predictions'],a['finish'],a['lengths'],strict=True),1):
            status = '截断' if f=='length' else '正确' if y else '错误'
            answer = '—' if f=='length' else (p or '未提取')
            color = 'ok' if y else 'cut' if f=='length' else 'bad'
            attempts.append(f'<tr><td>{j}</td><td class="{color}">{status}</td><td>{fmt(answer)}</td><td>{n:,}</td></tr>')
        extra = ''
        if o:
            counts = row['olmo_correct_out_of_8'].split('|')
            extra = ' · OLMo 记录 ' + '、'.join(fmt(n)+'/8' for n in counts)
        source = ' · '.join(sorted(t for t in tags if t.startswith(('Think-1-5/','Cascade/'))))
        cards.append(f'''<details class="{badge} h{hits}"><summary><b>{hits}/4</b>
<span>{label} · {key}</span><div>{fmt(q["question"][:104])}{"…" if len(q["question"])>104 else ""}</div></summary>
<section><p class="question">{fmt(q["question"])}</p><p>标答 <strong>{fmt(q["answer"])}</strong>{extra}</p>
<table><thead><tr><th>采样</th><th>判分</th><th>提取答案</th><th>回答 tokens</th></tr></thead>
<tbody>{''.join(attempts)}</tbody></table>
<p class="source">本地来源 {fmt(q["source"])}<br>公开匹配 {fmt(source)}</p></section></details>''')
    assert len(cards)==len(set(r['id'] for r in selected))==247
    assert [sum(v for (o,c,h),v in matrix.items() if h==n) for n in (1,2,3)]==[82,80,85]
    assert [sum(v for (o,c,h),v in matrix.items() if test(o,c)) for test in
            (lambda o,c:o,lambda o,c:c,lambda o,c:o and c)]==[114,196,63]
    start = '''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Granite 3B · 247 道数学题对照</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;background:#f5f5ee;color:#142e32;margin:auto;max-width:910px;padding:24px 16px 80px}
header{margin:14px 0 24px}small,.source,summary span{font:13px/1.6 monospace;color:#49616b}h1{line-height:1.23;margin:12px 0;font-size:clamp(25px,4vw,38px)}
p{overflow-wrap:anywhere}main{counter-reset:found}input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;padding:6px 11px;border:1px solid #c8d3cd;border-radius:20px;margin:0 4px 8px 0;font-size:14px}
input:checked+label{background:#135a56;color:white;border-color:#135a56}input:focus-visible+label{outline:3px solid #ec984a}
details{background:#fff;border-bottom:1px solid #d5dedc;counter-increment:found}summary{cursor:pointer;padding:14px 16px}
summary b{margin:0 9px;color:#135a56}summary div{white-space:nowrap;text-overflow:ellipsis;overflow:hidden;margin-top:4px}
details[open] summary div{display:none}details[open]{margin:10px 0;border-left:3px solid #135a56}section{padding:0 16px 5px}
.question{white-space:pre-wrap;font:16px/1.55 ui-monospace,monospace;margin:0}table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{padding:7px 4px;border-bottom:1px solid #dae1dd;overflow-wrap:anywhere;text-align:left}th{font-size:13px;background:#f2f6f5}
td:last-child,th:last-child{text-align:right}td:first-child,th:first-child{width:12%}.ok{color:#08704c}.bad{color:#b23c24}.cut{color:#856016}
#fo:checked~details:not(.o),#fc:checked~details:not(.c),#fb:checked~details:not(.b),#f1:checked~details:not(.h1),#f2:checked~details:not(.h2),#f3:checked~details:not(.h3){display:none}
footer:after{content:counter(found) ' 道题'}footer{text-align:right;padding-top:14px}
</style><header><small>GRANITE 4.1 3B　/　11.1B SFT　/　32K 回放</small>
<h1>OLMo 与 Cascade 的 247 道候选题</h1>
<p>在 Granite 已测的 13,273 题中，247 道通过严格筛选，并匹配 OLMo Think 1–5/8 或 Cascade。两组有 63 道重叠。点击题目查看原始题干、标答和 Granite 四次采样的提取结果。</p>
<p>采样总长为 64K，按含提示的 32K 总长回放。截断行隐藏原答案。OLMo 多条分数来自同一道题的多行公开记录。标答沿用本地题库，仍需检查歧义和错标。</p></header><main>'''
    filters = options('src',[('fa','全部 247'),('fo','OLMo 114'),('fc','Cascade 196'),('fb','交集 63')])
    filters += '<br>' + options('hits',[('f0','所有难度'),('f1','1/4 正确'),('f2','2/4 正确'),('f3','3/4 正确')])
    body = start + filters + ''.join(cards) + '<footer>当前筛选共 </footer></main></html>'
    HTMLParser().feed(body)
    assert body.count('<details ')==247 and body.count('<tr>')==247*5
    save('review.html',body)
    save_csv('focus_ids.csv',selected)
    print(matrix)


if __name__=='__main__':
    main()
