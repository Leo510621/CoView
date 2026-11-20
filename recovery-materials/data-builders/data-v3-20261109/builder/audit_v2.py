"""Reread v2 question, options and public camera descriptions, with original-pixel coverage notes."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import re
D=Path(__file__).resolve().parent
V2=D.parents[1]/"data-multiview-20261109"/"release"
def read(path):return list(map(json.loads,path.read_text().splitlines()))
def write(path,data):path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))

def road_axis(text):
    if re.search(r'horizontal|left to right',text,re.I):return 'h'
    if re.search(r'vertical|bottom toward the top|runs down the frame',text,re.I):return 'v'
    if 'diagonally' in text.lower():return 'diagonal-unspecified'
    return None

def gold_axis(x):
    return ('h' if 'horizontal' in x else 'v' if 'vertically' in x else 'diagonal')

# Facts visible in both cameras were left available. No vehicle heading, paint, count or coordinates
# occur in this bank. A pair applies to all reviewed timestamps unless a named timestamp differs.
C={
'23':('Shows the divided lanes next to the garden paths.','Looks across the planted median toward the far sidewalk.'),
'25':('Covers the boulevard beside the waterfront park.','Frames the lanes and the plantings across from the built-up frontage.'),
'28':('Looks across the tree canopy at the roadside parking bays.','Overlooks the corridor between the apartment towers and wooded grounds.'),
'29':('Frames the landscaped sidewalk and the lanes beside it.','Overlooks the divided roadway between the trees and the paved forecourt.'),
'30':('Frames the planted median and the sidewalk immediately across the lanes.','Overlooks the corridor between the commercial plaza and the waterfront.'),
'63':('Faces the apartment frontage and the lanes immediately below it.','Looks between apartment blocks over the boulevard and adjoining blocks.'),
'69':('Frames the curb and the wide paved sidewalk at the commercial frontage.','Overlooks the corridor between the houses and the commercial rooftops.'),
'70':('Frames the central planting strip and the gardens at the curb.','Looks between the storefronts and the large pale stone buildings.'),
'74':('Faces the street-level frontage and the curbs beside the housing blocks.','Overlooks the avenue between apartment buildings and access streets.'),
'76':('Overlooks the planted island, a small building and the junction approach.','Shows the junction and the approach beside the outer edge of the planted island.'),
'78':('Shows the stop lines, the turning lanes and a low roof beside the intersection.','Looks past the corner building toward the junction and its approaches.'),
}
override={
('29','00000698','UAV1'):'Frames the marked junction box and pedestrian crossing beside the paved square.',
('29','00000698','UAV2'):'Looks across the plaza toward the curved commercial facade.',
('29','00000050','UAV2'):'Overlooks the carriageways between the trees and the broad sidewalk.',
('30','00000415','UAV2'):'Overlooks the junction between the plaza and the wooded grounds.',
('30','00000499','UAV2'):'Overlooks the avenue between the tall apartment frontage and the wooded park.',
('74','00000474','UAV1'):'Frames the intersection between the wooded lot and nearby building fronts.',
('74','00000550','UAV1'):'Frames the intersection between the wooded lot and nearby building fronts.',
('74','00000474','UAV2'):'Looks between the tall apartment tower and pale office roofs toward their access street.',
('74','00000550','UAV2'):'Looks between the tall apartment tower and pale office roofs toward their access street.',
}
rows={sp:read(V2/f'{sp}.jsonl') for sp in ('train','val')}
evidence={e['episode_id']:e for sp in rows for e in read(V2/f'{sp}-evidence.jsonl')}
axis_tasks=('vehicle-axis','compare-axis')
scope=set()
for x in rows['train']:
    if evidence[x['episode_id']]['task'] in axis_tasks:
        scope.update([x['local_image'],*(c['image'] for c in x['collaborators'])])
canonical={}
for pic in sorted(scope):
    seq,t,v=Path(pic).stem.split('-')
    canonical[pic]=override.get((seq,t,v),C[seq][int(v[-1])-1])
val17=next(x for x in rows['val'] if x['episode_id']=='coview-visual-val-00017')
rail=next(c for c in val17['collaborators'] if c['id']=='UAV3')
canonical[rail['image']]='Looks along the curved street beside the elevated rail corridor.'
write(D/'fixed-camera-captions.jsonl',[{'image':p,'description':d} for p,d in sorted(canonical.items())])
changes=[];audit=[];tally=Counter(); infer=Counter(); validation=[]
for sp,items in rows.items():
    for x in items:
        rid=x['episode_id']; k=evidence[rid];t=k['task'];local=x['annotations']['local_view_id']; need=k['needs_collaboration']
        vs=[dict(id=local,image=x['local_image'],description=x['annotations']['local_view_description']),*x['collaborators']]
        fixed={c['id']:canonical[c['image']] for c in vs if c['image'] in canonical and canonical[c['image']]!=c['description']}
        if fixed:changes.append(dict(episode_id=rid,captions=fixed,reason='Fixed camera coverage from reviewed pixels; removes vehicle-axis proxies or side-of-road answer.'))
        reason=None; entailed=None
        if t in axis_tasks:
            c=next(c for c in vs if c['id']==(x['annotations']['official_partner'] if need else local))
            orient=road_axis(c['description']); g=x['options'][x['answer']]
            reason='Road axis can predict a vehicle-axis answer; vehicle orientation is not logically implied by road orientation.'
            leg='collaboration' if need else 'local'
            tally[leg,t]+=1
            if t=='vehicle-axis':
                infer[leg,'all']+=1
                if orient in ('h','v'):
                    infer[leg,'covered']+=1
                    if gold_axis(g)==orient:infer[leg,'correct']+=1
            entailed='proxy; local caption is metadata only' if not need else 'proxy; candidate caption is public'
        if rid=='coview-visual-val-00017':
            reason='The requested side of the rail supports is explicitly stated by left flank in the correct camera description.'
            entailed='direct public caption answer'
        if reason:audit.append(dict(episode_id=rid,split=sp,task=t,classification=entailed,reason=reason))
write(D/'caption-replacements.jsonl',changes)
write(D/'flagged-v2.jsonl',audit)
summary={'v2_rows':{s:len(a) for s,a in rows.items()},'axis_families':[dict(route=route,task=t,n=n) for (route,t),n in sorted(tally.items())],
         'simple_h_or_v_caption_proxy':{leg:{k:infer[leg,k] for k in ('all','covered','correct')} for leg in ('local','collaboration')},'distinct_axis_camera_photos_reviewed':len(scope),'fixed_captions_including_validation_camera':len(canonical),'patches_by_split':dict(Counter('val' if x['episode_id'] in {r['episode_id'] for r in rows['val']} else 'train' for x in changes)),
         'question_prompt_risk':['coview-visual-val-00003','coview-visual-val-00011','coview-visual-val-00023','coview-visual-val-00030'],
         'direct_caption_conflict':['coview-visual-val-00017'],'definition':'Only an explicit or entailed choice is labeled direct; road orientation gives a directional vehicle prior and many counterexamples. Local caption is not present in the current planner serialization, and neither local nor candidate descriptions are in the answer context. Locally stored captions were corrected alongside offered candidate captions for source consistency.'}
(D/'v2-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
