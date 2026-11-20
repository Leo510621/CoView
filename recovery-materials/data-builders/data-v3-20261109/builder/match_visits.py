"""Derive a visit schedule from VAL's four public *task counts*, using no validation answers or scores."""
import json,sys,math,random
from collections import Counter,defaultdict
from pathlib import Path
from scipy.optimize import milp,Bounds,LinearConstraint
import numpy as np
def read(path):return list(map(json.loads,path.open()))
def kind(r):return len(r['collaborators']) if r['annotations']['needs_collaboration'] else 0
root=Path(sys.argv[1]);rows=read(root/'train-main.jsonl'); val=Counter(kind(r) for r in read(root/'val.jsonl'))
bank=Counter(kind(r) for r in rows);factor=max(math.ceil(bank[t]/val[t]) for t in val);plan={t:factor*v for t,v in val.items()}
byid={r['episode_id']:r for r in rows};parent={i:i for i in byid}
def find(k):
 while k!=parent[k]:parent[k]=parent[parent[k]];k=parent[k]
 return k
def link(ids):
 kept=[k for k in ids if k in byid]
 if kept:
  for k in kept[1:]:parent[find(k)]=find(kept[0])
keys=defaultdict(list)
for e in read(root/'train-evidence.jsonl'):
 if e['episode_id'] not in byid:continue
 for name in ('option_mapping_group','pair_id','diagnostic_group'):
  if e.get(name):keys[name,e[name]].append(e['episode_id'])
for ids in keys.values():link(ids)
for g in read(root/'public-input-controls.jsonl'):link(g['episode_ids'])
blocks=defaultdict(list)
for k in byid:blocks[find(k)].append(byid[k])
blocks=list(blocks.values())
# Choose the integer visit count nearest the per-task target for each block, keeping all members together.
cols=[];loss=[];upper=max(math.ceil(plan[t]/bank[t]) for t in bank)+1
for i,g in enumerate(blocks):
 for count in range(1,upper+1):
  cols.append((i,count));loss.append(sum((count-plan[kind(r)]/bank[kind(r)])**2 for r in g))
n=len(blocks);mat=np.zeros((n+16,len(cols)))
for j,(i,cnt) in enumerate(cols):
 mat[i,j]=1
 for r in blocks[i]:mat[n+kind(r)*4+'ABCD'.index(r['answer']),j]+=cnt
rhs=[1]*n+[plan[t]//4 for t in range(4) for _ in 'ABCD']
res=milp(np.asarray(loss),integrality=np.ones(len(cols)),bounds=Bounds(0,1),constraints=LinearConstraint(mat,rhs,rhs),options={'mip_rel_gap':0})
if not res.success:raise ValueError(res.message)
visits={}
for value,(i,cnt) in zip(res.x,cols):
 if value>.5:
  for r in blocks[i]:visits[r['episode_id']]=cnt
assert set(visits)==set(byid)
rng=random.Random(20261109);seq=[]
for level in (1,2,3):
 for round_no in range(1,1+max(visits.values())):
  available=[i for i,r in byid.items() if r['annotations']['difficulty']==level and visits[i]>=round_no]
  rng.shuffle(available);seq+=available
totals=Counter((kind(byid[i]),byid[i]['answer']) for i in seq)
assert all(totals[t,c]==plan[t]//4 for t in range(4) for c in 'ABCD')
assert len(seq)==sum(plan.values()) and set(seq)==set(byid) and sorted(byid[i]['annotations']['difficulty'] for i in seq)==[byid[i]['annotations']['difficulty'] for i in seq]
(root/'train-valmix-schedule.json').write_text(json.dumps(seq,indent=2)+'\n')
(root/'valmix-summary.json').write_text(json.dumps(dict(unique_questions=len(byid),training_visits=len(seq),additional_visits=len(seq)-len(byid),visits_by_task=plan,repeat_histogram=dict(Counter(visits.values())),validation_task_counts=dict(val),basis='Exact task and answer-position proportions; all main-bank questions kept, registered contrast groups repeated together.',validation_answers_used=False),ensure_ascii=False,indent=2)+'\n')
print(len(byid),len(seq),plan)
