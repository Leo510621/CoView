"""Verify the public exports and privately annotated visual actions, independently of the solver."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import re
import sys
D=Path(__file__).resolve().parent;V2=D.parents[1]/'data-multiview-20261109';V1=D.parents[1]/'data-rebuild-20261109'
sys.path.insert(0,str(V2/'builder'));sys.dont_write_bytecode=True
from verify_v2 import verify_tiles
from build_v2 import CORPUS,SUPPLEMENT,read,stratum,input_key
sys.path.insert(0,str(V1))
from geometry import boxes,REMOTE,contains
def req(cond,msg):
    if not cond:raise ValueError(str(msg))
def photo_map(row):
    return {row['local_image']:row['annotations']['local_view_description'],**{c['image']:c['description'] for c in row['collaborators']}}
def verify(out):
    labels='ABCD'
    old_rows={r['episode_id']:r for s in ('train','val') for r in read(V2/'release'/f'{s}.jsonl')}
    old_keys={e['episode_id']:e for s in ('train','val') for e in read(V2/'release'/f'{s}-evidence.jsonl')}
    extra=read(out/'extra-image-assignments.jsonl');allpics={CORPUS+r['image']:r for r in read(V1/'split/image_assignments.jsonl')}
    for x in extra:
        name=SUPPLEMENT+x['image'];req(name not in allpics,name);allpics[name]=x
    src_records={x['id']:x for x in read(V1/'split/original_episode_assignments.jsonl')}
    captions={x['image']:x['description'] for x in read(out/'canonical-camera-captions.jsonl')}
    quarantine={x['episode_id']:x['reason'] for x in read(out/'quarantine.jsonl')}
    log={x['episode_id']:x for x in read(out/'amendments.jsonl')};report={'splits':{},'source_overlap':{},'v2':{}}
    geo={'train':defaultdict(set),'val':defaultdict(set)}
    allids=set();seen=set();frozen=json.loads((V2/'release/matched-groups.json').read_text());req(frozen==json.loads((out/'matched-groups.json').read_text()),'diagnostic group file changed')
    req(not(out/'test.jsonl').exists(),'unexpected TEST export')
    for sp in ('train','val'):
        rs=read(out/f'{sp}.jsonl');ks=read(out/f'{sp}-evidence.jsonl');key={k['episode_id']:k for k in ks}
        ids=[r['episode_id'] for r in rs]; req(len(ids)==len(set(ids))==len(ks)==len(key) and set(ids)==key.keys() and not allids.intersection(ids),'IDs or proof records inconsistent');allids.update(ids)
        bymenu=defaultdict(Counter);wds=defaultdict(set);caps=defaultdict(set);pct=Counter();pair=defaultdict(list);layouts=defaultdict(set);registered=defaultdict(set);geometry=Counter();changed=Counter();option_changes=Counter();source_counts=Counter()
        for r in rs:
            rid=r['episode_id'];k=key[rid];v=r['annotations'];need=v['needs_collaboration'];cs=r['collaborators'];kind='local' if not need else str(len(cs))
            req(r['split']==sp and need==k['needs_collaboration'] and v['difficulty']==k['difficulty'],rid)
            req(len({c['id'] for c in cs}|{v['local_view_id']})==len(cs)+1,rid)
            req(list(r['options'])==list(labels) and len(set(r['options'].values()))==4 and r['options'].get(r['answer'])==k['gold_text'],rid)
            req(input_key(r) not in seen,f'{rid} duplicate inputs');seen.add(input_key(r))
            imgs=[r['local_image'],*(c['image'] for c in cs)]; req(len(imgs)==len(set(imgs)) and all(i in allpics for i in imgs),rid)
            pictexts=photo_map(r);req(len({s.strip().casefold() for s in pictexts.values()})==len(imgs) and all(s and len(s.split())<=40 for s in pictexts.values()),rid)
            for img in imgs:
                if img in captions:req(pictexts[img]==captions[img],f'inconsistent caption: {rid} / {img}')
            m=[allpics[p] for p in imgs];allowed=('train',) if sp=='train' else ('test','val')
            req(all(x['partition'] in allowed and x['scene']==k['scene'] for x in m) and m[0]['capture']==r['source_group']==k['capture'],rid)
            req(k.get('pair_id') or len({x['capture'] for x in m})==1,rid)
            for x in m:
                geo[sp]['images'].add(x['image']);geo[sp]['scenes'].add(x['scene']);geo[sp]['captures'].add(x['capture'])
            for ref in k['source_episode_ids']:
                req(ref in src_records and src_records[ref]['capture'] in {x['capture'] for x in m},f'{rid}: ungrounded source reference {ref}');geo[sp]['source_ids'].add(ref)
            ev=k['evidence'];tg=ev.get('target_bbox_xyxy') or ev.get('roi_xyxy_normalized') or ev.get('examined_region_xyxy')
            if need:
                target=[c for c in cs if c['id']==v['official_partner']]
                req(len(target)==1 and allpics[target[0]['image']]['image']==ev.get('target_image'),rid)
                rect=ev.get('verified_remote_rect')
                req(tg and rect and tuple(rect) in REMOTE and contains(rect,boxes(tg)),f'{rid}: unreachable remote evidence');geometry['remote']+=1
            else:req(v['official_partner'] is None and ev.get('target_image',m[0]['image'])==m[0]['image'],rid)
            tiles=ev.get('verified_local_tiles') or ev.get('local_tiles')
            if tiles:
                verify_tiles(tiles);geometry['local']+=1
                lb=ev.get('local_support_boxes') or (tg if not need else None)
                if lb:
                    ii={int(t[1:])-1 for t in tiles}
                    for x,y,X,Y in boxes(lb):
                        for j in range(16):
                            if min(X,j%4/4+.25)>max(x,j%4/4)+1e-6 and min(Y,j//4/4+.25)>max(y,j//4/4)+1e-6:
                                req(j in ii,f'{rid}: required local pixels outside selected tiles')
            else:req(need,rid)
            bymenu[kind][r['answer']]+=1;wds[kind].add(r['question']);caps[kind].add(k['capture'])
            pct[kind]+=bool(re.search(r'\d(?:\.\d+)?%',r['question']));source_counts[m[0]['suite'] if 'suite' in m[0] else m[0]['scene'].split('/')[0]]+=1
            if rid in old_rows:
                o=old_rows[rid];ok=old_keys[rid]
                req(o['split']==r['split'],rid)
                actual_change=(o['question']!=r['question'] or photo_map(o)!=pictexts or o['annotations']['needs_collaboration']!=need or set(o['options'].values())!=set(r['options'].values()) or ok['gold_text']!=k['gold_text'])
                req(not actual_change or rid in log,f'{rid}: unlogged revision')
                if k['v3_origin']['kind']=='retained_v2':
                    for field in ('question','source_group','local_image'):req(o[field]==r[field],rid)
                    req(set(o['options'].values())==set(r['options'].values()) and ok['gold_text']==k['gold_text'] and ok['evidence']==ev,rid)
                for f in ('pair_id','pair_member','option_mapping_group','diagnostic_group'):
                    if ok.get(f) is not None:req(k.get(f)==ok[f],rid)
                if o['options']!=r['options']:option_changes['replaced' if k['v3_origin']['kind']=='replacement' else 'retained']+=1
            else:req(k['v3_origin']['kind']=='addition',rid)
            changed[k['v3_origin']['kind']]+=1
            if k.get('pair_id'):pair[k['pair_id']].append(r)
            for g in {k.get('option_mapping_group'),k.get('diagnostic_group')}-{None}:
                layouts[g,r['question'],tuple(sorted(r['options'].values()))].add(tuple(r['options'].values()));registered[g].add(rid)
        for name,items in pair.items():
            req(len(items)==2,name);a,b=items
            req(all(a[k]==b[k] for k in ('local_image','question','options')) and a['answer']!=b['answer'],name)
            req([(c['id'],c['description']) for c in a['collaborators']]==[(c['id'],c['description']) for c in b['collaborators']],f'{name}: route descriptions differ')
        for g in frozen[sp]:req(set(g['episode_ids'])<=registered[g['group']],g['group'])
        req(all(len(v)==1 for v in layouts.values()),'matched options changed')
        for n,c in bymenu.items():req(len({c[k] for k in labels})==1,f'{sp}/{n} imbalance {c}')
        if sp=='train':
            req(ids==json.loads((out/'train-schedule.json').read_text()),'schedule order')
            curr=read(out/'curriculum.jsonl')
            req(ids==[a['episode_id'] for a in curr] and [r['annotations']['difficulty'] for r in rs]==sorted(r['annotations']['difficulty'] for r in rs),'difficulty')
            req(all(a['route']==stratum(r) and a['position']==i+1 for i,(r,a) in enumerate(zip(rs,curr))), 'curriculum mismatch')
        report['splits'][sp]={'rows':len(rs),'routes':{n:{'n':sum(c.values()),'ABCD':[c[k] for k in labels],'distinct_question_texts':len(wds[n]),'captures':len(caps[n]),'explicit_percentage':pct[n]} for n,c in bymenu.items()},
            'sources':source_counts,'resources':{k:len(v) for k,v in geo[sp].items()},'pair_groups':len(pair),'production_geometry':geometry,'change_status':changed,'option_reorders_vs_v2':option_changes}
    req(set(old_rows).issubset(allids|set(quarantine)) and not (allids&set(quarantine)) and set(quarantine)<=set(old_rows),'v2 completeness')
    for k in ('images','scenes','captures','source_ids'):
        shared=geo['train'][k]&geo['val'][k];report['source_overlap'][k]=len(shared);req(not shared,f'cross-fold {k}: {shared}')
    from register_controls import review
    finalized=[r for sp in ('train','val') for r in read(out/f'{sp}.jsonl')]
    controls=read(out/'public-input-controls.jsonl')
    actual=review(controls,finalized)
    req(actual==controls,'registered controls differ after reread')
    report['registered_v3_controls']=dict(Counter(c['protocol'] for c in actual))
    report['v2']={'rows':len(old_rows),'retained_or_revised':len(set(old_rows)&allids),'quarantined':len(quarantine),'source_description_overrides':len(captions)}
    return report
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('release',type=Path);print(json.dumps(verify(p.parse_args().release),indent=2))
