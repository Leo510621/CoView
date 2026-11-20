"""Repair a leading question and a redundant tree-color item using the existing scenes and cameras."""
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;v2=D.parents[1]/'data-multiview-20261109';v1=D.parents[1]/'data-rebuild-20261109'
sys.path.insert(0,str(v1));from geometry import boxes,REMOTE,contains
def read(p):return list(map(json.loads,p.read_text().splitlines()))
public={x['episode_id']:x for x in read(v2/'release/train.jsonl')}; keys={x['episode_id']:x for x in read(v2/'release/train-evidence.jsonl')}; out=[]
facts=[
('coview-multiview-v2-train-visual-pool-0002','What sits across the two narrow white lane lines just before the left end of the tree-lined zebra crossing?','A quadcopter|A traffic bollard|A parked bicycle|An empty patch of road',(202,182,317,273),'A four-rotor craft lies across the two solid white lines immediately adjoining the striping at the curb.','The two other cameras look through foliage at a straight stretch of lanes. Neither shows the zebra crossing and the aircraft at its left curb.','Original wording suggested the zebra crossing as the answer; the new item asks for the actual object at the road markings.'),
('coview-multiview-v2-train-visual-pool-0019','From the steep courtyard view, what separates the aircraft nearest the blue tower from its projecting base?','A visible gap of pale paving|Its silhouette meets the blue facade|A row of shrubs|A striped crossing',(338,124,382,179),'A visible gap of pale paving separates the quadcopter from the projected bottom corner of the glass facade.','The oblique courtyard camera sees the aircraft by the tree row, and the far camera sees the banded office block. Neither shows this projection against the foot of the blue tower.','The original tree-color question repeated the same static foreground tree and gold as extra-root-0037 at a different frame.')]
for uid,q,opts,px,obs,why,ch in facts:
 r=public[uid]; k=keys[uid]; x=r['annotations'];target=x['official_partner'];options=opts.split('|');rel=lambda p:p.split('/AirCopBench/')[-1]
 raw={'question':q,'local_image':rel(r['local_image']),'local_view_id':x['local_view_id'],'local_view_description':x['local_view_description'],'collaborators':[dict(c,image=rel(c['image'])) for c in r['collaborators']],'difficulty':x['difficulty'],'source_episode_ids':k['source_episode_ids'],'needs_collaboration':True,'correct_partner':target,'choices':options,'gold_text':options[0]}
 b=[round(v/(800,450)[j%2],6) for j,v in enumerate(px)];available=[z for z in REMOTE if contains(z,boxes(b))];assert available;rect=min(available,key=lambda z:((z[2]-z[0])*(z[3]-z[1]),(z[0]+z[2]-16*(b[0]+b[2]))**2+(z[1]+z[3]-16*(b[1]+b[3]))**2))
 photo=next(c['image'] for c in raw['collaborators'] if c['id']==target)
 raw['evidence']={'task':'landmark_occlusion' if uid.endswith('0019') else 'crossing_object','target_image':photo,'target_bbox_xyxy':b,'remote_crop_grid_xyxy':rect,'observation':obs,'alternative_visibility':why,'review_sheet':'builder/caption-review/'+uid+'.jpg'}
 out.append({'episode_id':uid,'row':raw,'reason':ch})
 sheet=Image.new('RGB',(1440,232),'white');d=ImageDraw.Draw(sheet)
 for j,f in enumerate([raw['local_image'],*[c['image'] for c in raw['collaborators']],photo]):
  p=Path(f); im=Image.open(v2/'visual/images/views'/(p.parts[-3]+'-'+p.name))
  if j==3:
   w,h=im.size;im=im.crop(tuple(round(v*(w,h)[i%2]/16) for i,v in enumerate(rect)))
  im.thumbnail((356,200));sheet.paste(im,(360*j,24));d.text((360*j,4),('Local' if not j else 'Crop' if j==3 else 'Offered')+' '+p.parent.name,fill='black')
 sheet.save(D/'caption-review'/(uid+'.jpg'))
(D/'static-replacements.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out))
