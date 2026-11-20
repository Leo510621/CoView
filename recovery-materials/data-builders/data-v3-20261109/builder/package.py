from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,shutil
root=Path(__file__).resolve().parents[1]
work=root/'release'
# Package just the referenced new stills. The AirCop originals and older supplement stills already reside on the device.
published={p['image'] for p in map(json.loads,(root/'field/image_assignments.jsonl').open())}
with ZipFile(root/'CoView-visual-v3.zip','w',ZIP_DEFLATED,compresslevel=4) as z:
 for f in sorted(work.glob('*')):
  if f.is_file():z.write(f,'release/'+f.name)
 for area,filters in {'builder':['v2-audit.json','fixed-camera-captions.jsonl','static-replacements.jsonl'],
                       'single':['trace.jsonl','verification.json','replacements.jsonl','review/anchor-*.jpg'],
                       'multi':['pool.jsonl','verification.json','*.md','review/*.jpg'],
                       'field':['pool.jsonl','image_assignments.jsonl','F?-sources.json','review/*.jpg'],
                       'val':['replacements.jsonl','review/*.jpg']}.items():
  for glob in filters:
   for f in sorted((root/area).glob(glob)):z.write(f,str(f.relative_to(root)))
 for name in sorted(published):z.write(root/'field/images'/name,'supplement-images/'+name)
 z.writestr('使用说明.txt','release 包含正式全量题库、自然语言主训练清单和单一验证集。正式清单直接引用服务器上已解码的图片路径。本包附本次新增的同步图像。既有 AirCopBench 原图与 v2 补充图在服务器原路径读取。source split definitions, release photos and annotations are preserved.\n')
with ZipFile(root/'CoView-visual-v3.zip') as z:
 assert z.testzip() is None
 for name in ('train','train-main','val'):
  assert z.read('release/'+name+'.jsonl')==(work/(name+'.jsonl')).read_bytes()
 assert len([p for p in z.namelist() if p.startswith('supplement-images/')])==len(published)
 print(len(z.namelist()),'zip entries verified')
