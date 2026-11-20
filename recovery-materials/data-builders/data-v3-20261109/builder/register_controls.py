"""Register recurring visual contrasts and freeze their nonpixel inputs before answer balancing."""
from collections import defaultdict
import random

def freeze(records,split):
    texts,menus=defaultdict(list),defaultdict(list)
    for row,key in records:
        if not row['annotations']['needs_collaboration'] or len(row['collaborators'])<2:
            continue
        origin=key['v3_origin']['kind']
        eligible=key['pool']=='visual/pool.jsonl' or origin in ('addition','replacement')
        if not eligible:continue
        menu=tuple(sorted((c['id'],c['description']) for c in row['collaborators']))
        sig=(row['question'],row['annotations']['local_view_id'],menu, tuple(sorted(row['options'].values())))
        texts[sig].append((row,key))
        if origin=='addition':
            pix=tuple(sorted((c['id'],c['description'],c['image']) for c in row['collaborators']))
            menus[row['local_image'],row['annotations']['local_view_id'],pix].append((row,key))
    groups=[]
    for sig,g in texts.items():
        if len({r['source_group'] for r,k in g})<2:continue
        if len({(r['annotations']['official_partner'],k['gold_text']) for r,k in g})<2:continue
        if any(k.get('pair_id') for _,k in g):continue
        mapped={k['option_mapping_group'] for r,k in g if k.get('option_mapping_group')}
        if len(mapped)>1:raise ValueError('multiple registered option layouts for identical visual contrast')
        idx=f'{split}-same-question-{len(groups)+1:03}'
        mapping=next(iter(mapped),idx)
        groups.append((idx,'same_question_across_frames',g))
        for r,k in g:k['option_mapping_group']=mapping
    for sig,g in menus.items():
        if len({r['question'] for r,k in g})<2 or len({r['annotations']['official_partner'] for r,k in g})<2:continue
        idx=f'{split}-same-images-{len(groups)+1:03}'
        groups.append((idx,'same_inputs_different_request',g))
    # A trajectory may be both a temporal contrast and a same-frame request contrast.
    components={}
    proposed={}
    for _,_,g in groups:
        merged={r['episode_id'] for r,k in g}
        for rid in list(merged):merged.update(components.get(rid,()))
        for rid in merged:components[rid]=merged
        proposed.update({r['episode_id']:r for r,k in g})
    marked={}
    for rid in sorted(proposed):
        group=components[rid];uid=min(group)
        if uid in marked:continue
        order=sorted(c['id'] for c in proposed[uid]['collaborators'])
        random.Random('v3/fixed-public-menu/'+uid).shuffle(order)
        for id_ in group:
            row=proposed[id_];assert sorted(c['id'] for c in row['collaborators'])==sorted(order)
            row['collaborators'].sort(key=lambda c:order.index(c['id']))
            marked[id_]=order
    return [dict(group=name,protocol=kind,episode_ids=[r['episode_id'] for r,k in g],
                 offered_order=marked[g[0][0]['episode_id']]) for name,kind,g in groups]

def review(groups,rows):
    by_id={r['episode_id']:r for r in rows}; results=[]
    for item in groups:
        members=[by_id[r] for r in item['episode_ids']]
        order=item['offered_order']
        assert len({tuple((c['id'],c['description']) for c in r['collaborators']) for r in members})==1
        assert all([c['id'] for c in r['collaborators']]==order for r in members)
        assert len({r['annotations']['local_view_id'] for r in members})==1
        if item['protocol']=='same_question_across_frames':
            assert len({r['source_group'] for r in members})>=2
            assert len({(r['question'],tuple(r['options'].items())) for r in members})==1
        else:
            assert len({(r['local_image'],tuple(c['image'] for c in r['collaborators'])) for r in members})==1
            assert len({r['question'] for r in members})>=2 and len({r['annotations']['official_partner'] for r in members})>=2
        results.append({**item,'correct_partners':[r['annotations']['official_partner'] for r in members],'answers':[r['answer'] for r in members]})
    return results
