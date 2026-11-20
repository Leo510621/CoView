"""Show the public inputs and the two actual legal crops of the F1 question switch."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
imgs=root.parent/'data-multiview-20261109/extra/images'
def rows(f):return list(map(json.loads,f.open()))
data=rows(root/'release/train.jsonl');keys={r['episode_id']:r for r in rows(root/'release/train-evidence.jsonl')}
samples=[r for r in data if r['question'].startswith(('At the dirt spur beside','Inside the opening between two wheel tracks'))]
samples.sort(key=lambda r:r['annotations']['official_partner'])
assert len(samples)==2
assert samples[0]['local_image']==samples[1]['local_image'] and samples[0]['collaborators']==samples[1]['collaborators']
def picture(path):return Image.open(imgs/path.split('/CoViewSupplements/')[1]).convert('RGB')
def font(size):
 return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',size)
o=Image.new('RGB',(1140,570),'white');d=ImageDraw.Draw(o)
d.text((12,8),'One camera menu, two visual questions',fill='black',font=font(23))
stack=[('Local '+samples[0]['annotations']['local_view_id'],samples[0]['local_image'])]+[(c['id'],c['image']) for c in samples[0]['collaborators']]
for i,(name,path) in enumerate(stack):
 x=380*i+8;d.text((x,46),name,fill='black',font=font(16));a=picture(path);a.thumbnail((364,205));o.paste(a,(x,69))
for i,r in enumerate(samples):
 x=10+i*568;d.text((x,290),['Q1. Marking across the roadway','Q2. Position of the closest animal pair'][i],fill='black',font=font(19))
 target=r['annotations']['official_partner'];im=picture(next(c['image'] for c in r['collaborators'] if c['id']==target))
 rect=keys[r['episode_id']]['evidence']['verified_remote_rect'];w,h=im.size;a=im.crop([round(k/16*(w if j%2==0 else h)) for j,k in enumerate(rect)]);a.thumbnail((540,195))
 o.paste(a,(x,326));d.text((x,535),target+'   '+r['options'][r['answer']],fill='black',font=font(15))
o.save(root/'question-switch.jpg',quality=93)
