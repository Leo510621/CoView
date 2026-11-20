"""Select a nonrepeating natural-language TRAIN curriculum with the held-out single/multi ratio."""
import json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
root=Path(sys.argv[1])
def read(p):return list(map(json.loads,p.open()))
def route(r):
 return 0 if not r['annotations']['needs_collaboration'] else len(r['collaborators'])
def quota(s): return {str(i):dict(sorted(Counter(r['answer'] for r in s if route(r)==i).items())) for i in range(4)}
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
items=read(root/'train.jsonl');e={x['episode_id']:x for x in read(root/'train-evidence.jsonl')}
val=read(root/'val.jsonl')
assert sum(route(r)>1 for r in val)==5*sum(route(r)==1 for r in val)
# A question about the left side of a vehicle is allowed. These signatures denote a scaffolding protocol.
scaffold=re.compile(r'\d(?:\.\d+)?\s*%|\b(?:horizontal|vertical) bands?\b|\bband\s+[1-4]\b|\b(?:upper|lower)[ -](?:left|right) quarter\b|\bmiddle half\b|\b(?:same|that|this) quarter\b|\b(?:left|right|top|bottom) half of\b',re.I)
# Keep registered temporal and routing contrasts intact.
parent={r['episode_id']:r['episode_id'] for r in items}
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
shared={}
for key in e.values():
 i=key['episode_id']
 for f in ('pair_id','diagnostic_group','option_mapping_group','matched_group_id','v3_text_control'):
  if key.get(f):
   group=(f,str(key[f]))
   if group in shared:parent[find(i)]=find(shared[group])
   else:shared[group]=i
for g in read(root/'public-input-controls.jsonl'):
 members=[i for i in g['episode_ids'] if i in parent]
 for i in members[1:]:parent[find(i)]=find(members[0])
blocks=defaultdict(list)
for r in items:blocks[find(r['episode_id'])].append(r)
eligible=[rs for rs in blocks.values() if not any(scaffold.search(r['question']) for r in rs)]
# Select as many distinct multi-partner and local rows as possible. Never use any model result or VAL answers.
eq=[];lower=[];upper=[]
for i in range(4):
 for c in 'BCD':
  eq.append([sum((int(r['answer']==c)-int(r['answer']=='A')) for r in rs if route(r)==i) for rs in eligible]);lower.append(0);upper.append(0)
eq.append([sum(1 if route(r)>1 else -5 if route(r)==1 else 0 for r in rs) for rs in eligible]);lower.append(0);upper.append(0)
# Distribute training exposure across sources and different wordings when equal-sized optima exist.
raw=Counter(r['question'] for rs in eligible for r in rs)
weight=np.asarray([sum((4 if route(r)>1 else 1) + (1/raw[r['question']])*1e-4 for r in rs) for rs in eligible])
res=milp(-weight,integrality=np.ones(len(weight)),bounds=Bounds(0,1),
 constraints=LinearConstraint(coo_matrix(np.array(eq)).tocsr(),lower,upper),options={'mip_rel_gap':0})
if not res.success:raise RuntimeError(res.message)
want={r['episode_id'] for rs,x in zip(eligible,res.x) if x>.5 for r in rs}
main=[r for r in items if r['episode_id'] in want]
assert all(not scaffold.search(r['question']) for r in main)
assert sum(route(r)>1 for r in main)==5*sum(route(r)==1 for r in main)>0
assert all(len(set(c.values()))==1 and len(c)==4 for c in quota(main).values())
assert [r['annotations']['difficulty'] for r in main]==sorted(r['annotations']['difficulty'] for r in main)
(root/'train-main.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in main))
dump(root/'train-main-schedule.json',[r['episode_id'] for r in main])
dump(root/'coordinate-practice-ids.json',[r['episode_id'] for r in items if scaffold.search(r['question'])])
dump(root/'main-curriculum.json',dict(main_rows=len(main),answers=quota(main),
 distinct_questions=len({r['question'] for r in main}),distinct_multiple_questions=len({r['question'] for r in main if route(r)>1}),
 stages=dict(Counter(r['annotations']['difficulty'] for r in main)),
 eligible_before_balancing=len([r for rs in eligible for r in rs]), full_rows=len(items),
 rule='Keep complete registered groups, exclude explicit coordinate/band/quarter scaffolds, maximize available multi-partner cases with a 1:5 single-to-multiple ratio. Keep option order and nondecreasing difficulty. No oversampling. Local prevalence depends on the available natural local questions.'))
print(len(main),quota(main))
