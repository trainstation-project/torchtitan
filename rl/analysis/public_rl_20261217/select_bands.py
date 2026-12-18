import csv,json,sys,collections,statistics
from compare import src,key,normalize_integer,P
from pathlib import Path
from collections import defaultdict, Counter
dst=Path(__file__).resolve().parent/'transfer_10381'
d=json.loads((dst/'results.json').read_text())
for source in ['OLMo-Think','community-Qwen']:
 unique=set();raw=Counter();ints=Counter();pool=defaultdict(set)
 for q,y,f in src(source):
  if source=='OLMo-Think' and f['draws']!=8 or f['correct']<=0: continue
  raw[f['correct']]+=1
  unique.add(q.strip())
  try:v=normalize_integer(str(y))
  except Exception: v=None
  if v is None:continue
  ints[f['correct']]+=1
  pool[key(q)].add(v)
 print(source,raw,ints,len(unique),len(pool),sum(len(x)>1 for x in pool.values()))
ids=defaultdict(lambda: [[],[]])
for r in csv.DictReader(open(dst.parent/'matches.csv')):
 if r['source']=='OLMo-Think' and 'mixed8' in r['buckets']:i=0
 elif r['source']=='community-Qwen' and 'mixed' in r['buckets']:i=1
 else:continue
 ids[r['granite_id']][i].append(int(json.loads(r['published_metadata'])['correct']))
seen={x['problem_id']:x for x in map(json.loads,open(next((P/'filters').glob('*replay32k/live/outcomes.jsonl')))) if x['index']<10381}
assert len(seen)==10381
rows=[]
for k,(o,q) in sorted(ids.items()):
 x=seen.get(k,{})
 mo=statistics.mean(o) if o else 0
 mq=statistics.mean(q) if q else 0
 flag=mo>=4 or mq==3
 rows.append([k,'|'.join(map(str,o)),'|'.join(map(str,q)),int(flag),x.get('correct32',''),x.get('wrong_finished32',''),x.get('finish',[]).count('length') if x else ''])
assert len(rows)==7699
for i in (1,2):
 print(i,len([r for r in rows if r[i] and '|' in r[i]]))
for k,s in [('Ohi',[r for r in rows if r[1] and statistics.mean(map(int,r[1].split('|')))>=4]),('Qhi',[r for r in rows if r[2] and statistics.mean(map(int,r[2].split('|')))==3]),('both',[r for r in rows if r[3]]),('Olo',[r for r in rows if r[1] and statistics.mean(map(int,r[1].split('|')))<=2])]:
 b=[r for r in s if r[4]!='']
 print(k,len(s),len(b),sum(r[4]==0 for r in b),sum(r[4]>0 and r[5]>0 for r in b),sum(r[4] for r in b)/4/len(b),sum(r[6] for r in b)/4/len(b))
with (dst/'olmo_qwen_ids.csv').open('w') as fp:
 w=csv.writer(fp); w.writerow(['granite_id','olmo_correct_of_8','qwen_correct_of_4','olmo_avg_ge4_or_qwen_all_eq3','granite_correct_of_4','granite_finished_wrong','granite_cut'])
 w.writerows(rows)
print('max q acc plus cap over 4',sum(int(r['q_cut'])+int(r['q_right'])>4 for r in csv.DictReader(open(dst/'pairs.csv'))))