"""Build v3 from the immutable v2 manifests, source-frame annotations and reviewed amendments."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json
import re
import sys
import tempfile
import random
D=Path(__file__).resolve().parent
V3=D.parent
V2=V3.parent/'data-multiview-20261109'
V1=V3.parent/'data-rebuild-20261109'
sys.dont_write_bytecode=True
sys.path.insert(0,str(V2/'builder'))
from build_v2 import LABELS, CORPUS, SUPPLEMENT, SEED, read, dump, write_rows, proposed, balance, order_candidates, curriculum, stratum, input_key
from route_diagnostics import report_for

def old_files():
    records={}
    for sp in ('train','val'):
        keys={e['episode_id']:e for e in read(V2/'release'/f'{sp}-evidence.jsonl')}
        for row in read(V2/'release'/f'{sp}.jsonl'):
            records[row['episode_id']]=(row,keys[row['episode_id']])
    return records

def assets(files):
    sources={a['image']:a for a in read(V1/'split/image_assignments.jsonl')}
    extras=read(V2/'release/extra-image-assignments.jsonl')
    for path in files:extras+=read(path)
    for a in extras:
        f=a['image']; assert f not in sources and not Path(f).is_absolute() and '..' not in Path(f).parts,f
        sources[f]=dict(a,_runtime_root=SUPPLEMENT)
    return sources, extras

def source_name(path):
    return path.relative_to(V3).as_posix() if path.is_relative_to(V3) else str(path)

def camera_data(row):
    return {row['annotations']['local_view_id']:(row['local_image'],row['annotations']['local_view_description']),
            **{c['id']:(c['image'],c['description']) for c in row['collaborators']}}

def apply_captions(row,by_image):
    ann=row['annotations']
    if row['local_image'] in by_image: ann['local_view_description']=by_image[row['local_image']]
    for c in row['collaborators']:
        if c['image'] in by_image:c['description']=by_image[c['image']]

def add_record(raw,source,i,sources,rid=None):
    row,key=proposed(raw,source,i,sources)
    eid=rid or row['episode_id'].replace('coview-multiview-v2-', 'coview-data-v3-',1)
    row['episode_id']=key['episode_id']=eid
    key['pool']=source_name(source);key['v3_origin']={'kind':'replacement' if rid else 'addition','pool':key['pool'],'pool_row':i}
    key.pop('v2_origin',None)
    return row,key

def preferred_order(row,prior):
    # Keep v2's indexed gold label when a reviewed question now tests a different fact.
    if set(row['options'].values())==set(prior['options'].values()) and row['options'][row['answer']]==prior['options'][prior['answer']]:
        return dict(prior['options'])
    gold=row['options'][row['answer']]
    other=[s for s in row['options'].values() if s!=gold]
    rng=random.Random('coview-v3/order/'+prior['episode_id']);rng.shuffle(other)
    return {c:(gold if c==prior['answer'] else other.pop()) for c in LABELS}

def build(args):
    sources,extra=assets(args.extra_index);old=old_files()
    replacements={}; by_image={}; quarantined={}; log=[]
    for path in args.caption_map:
        for v in read(path):
            name=v['image']; value=v['description']; assert value and (name not in by_image or by_image[name]==value),name
            by_image[name]=value
    for path in args.replacements:
        for i, patch in enumerate(read(path)):
            rid=patch['episode_id']; assert rid in old and patch['reason'].strip(),rid
            if 'captions' in patch:
                photos=camera_data(old[rid][0])
                for cam,text in patch['captions'].items():
                    name=photos[cam][0]
                    assert name not in by_image or by_image[name]==text,(rid,name)
                    by_image[name]=text
            if 'row' in patch:
                assert rid not in replacements,rid
                replacements[rid]=(path.resolve(),i,patch)
    for file in args.quarantine:
        for entry in read(file):
            rid=entry['episode_id']; assert rid in old and rid not in replacements and rid not in quarantined and entry['reason'].strip(),rid
            quarantined[rid]=entry['reason']
    data={'train':[],'val':[]}; anchor_fields=('pair_id','pair_member','option_mapping_group','diagnostic_group','matched_group_id','matched_member','diagnostic_member','diagnostic_protocol')
    for rid,(prior,old_key) in old.items():
        if rid in quarantined:
            if any(old_key.get(k) for k in anchor_fields):raise ValueError(f'{rid}: never drop one member of a registered control')
            continue
        if rid in replacements:
            path,i,patch=replacements[rid];row,key=add_record(patch['row'],path,i,sources,rid)
            if row['split']!=prior['split']:raise ValueError(f'{rid}: changes train/validation membership')
            reasons=[patch['reason']]
            for f in anchor_fields:
                if old_key.get(f) is not None:key[f]=deepcopy(old_key[f])
            key['v3_origin']['previous_pool']=old_key['pool']
        else:
            row,key=deepcopy(prior),deepcopy(old_key);key['v3_origin']={'kind':'retained_v2'};reasons=[]
        apply_captions(row,by_image)
        if camera_data(row)!=camera_data(prior):
            reasons.append('Camera inputs or canonical image descriptions updated.')
        key['_old_options']=preferred_order(row,prior)
        if reasons:
            log.append({'episode_id':rid,'split':row['split'],'reasons':reasons,'question_replaced':row['question']!=prior['question'],
                        'previous_question':prior['question'] if rid in replacements else None,'previous_gold_text':old_key['gold_text'] if rid in replacements else None,
                        'previous_images':list(v[0] for v in camera_data(prior).values()) if rid in replacements else None,
                        'changed_camera_descriptions':{cam:[camera_data(prior).get(cam,(None,None))[1],desc] for cam,(image,desc) in camera_data(row).items()
                            if camera_data(prior).get(cam,(None,None))[1]!=desc}})
        data[row['split']].append((row,key))
    for path in args.pool:
        for i,raw in enumerate(read(path)):
            row,key=add_record(raw,path.resolve(),i,sources);apply_captions(row,by_image)
            data[row['split']].append((row,key))
    seen=set();ids=set()
    for items in data.values():
        for row,key in items:
            identity=input_key(row);rid=row['episode_id']
            if identity in seen or rid in ids:raise ValueError(f'{rid}: duplicate public question or identifier')
            seen.add(identity);ids.add(rid)
    counts={sp:Counter(('local' if not r['annotations']['needs_collaboration'] else len(r['collaborators'])) for r,k in items) for sp,items in data.items()}
    if args.inventory:
        print(json.dumps({sp:{k:[n,(-n)%4] for k,n in cs.items()} for sp,cs in counts.items()},indent=2));return
    if any(n%4 for cs in counts.values() for n in cs.values()):raise ValueError(f'{counts}: add reviewed rows for exact route/menu balance')
    if args.out is None or args.out.exists():raise ValueError('output must name a new release directory')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent,prefix='.assembling-v3-') as parent:
        out=Path(parent)/'release';out.mkdir()
        from register_controls import freeze,review
        registered=[]
        for sp,items in data.items():
            order_candidates(items)
            groups=freeze(items,sp)
            balance(items)
            registered.extend(review(groups,[r for r,k in items]))
            for r,k in items:k.pop('_old_options',None)
            if sp=='train':items=curriculum(items)
            write_rows(out/f'{sp}.jsonl',[r for r,k in items]);write_rows(out/f'{sp}-evidence.jsonl',[k for r,k in items])
            if sp=='train':
                dump(out/'train-schedule.json',[r['episode_id'] for r,k in items])
                write_rows(out/'curriculum.jsonl',[{'position':i+1,'episode_id':r['episode_id'],'difficulty':k['difficulty'],'route':stratum(r)} for i,(r,k) in enumerate(items)])
        write_rows(out/'public-input-controls.jsonl',registered)
        dump(out/'matched-groups.json',json.loads((V2/'release/matched-groups.json').read_text()))
        write_rows(out/'extra-image-assignments.jsonl',extra)
        write_rows(out/'amendments.jsonl',log)
        write_rows(out/'quarantine.jsonl',[{'episode_id':rid,'reason':why,'v2_row':old[rid][0],'v2_key':old[rid][1]} for rid,why in quarantined.items()])
        write_rows(out/'canonical-camera-captions.jsonl',[{'image':pic,'description':desc} for pic,desc in sorted(by_image.items())])
        from verify_v3 import verify
        report=verify(out);dump(out/'verification.json',report)
        from text_controls import evaluate
        dump(out/'text-identical-controls.json',evaluate(out));dump(out/'partner-selection-diagnostics.json',report_for(out));out.rename(args.out)
    print(json.dumps({'splits':counts,'amended_rows':len(log),'replacements':len(replacements),'quarantined':len(quarantined)},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('pool','replacements','quarantine','caption-map','extra-index'):
        p.add_argument('--'+arg,action='append',type=Path,default=[])
    p.add_argument('--inventory',action='store_true');p.add_argument('--out',type=Path)
    build(p.parse_args())
