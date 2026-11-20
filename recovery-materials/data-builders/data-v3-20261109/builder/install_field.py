"""Install previously unregistered synchronized TRAIN frames under the separate supplement source."""
import io,json,tarfile,subprocess,shlex
from pathlib import Path
here=Path(__file__).resolve().parents[1]
rows=list(map(json.loads,(here/'field/image_assignments.jsonl').open()))
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tar:
 for row in rows:
    name=row['image'];assert name.startswith('PlainsZebras/') and '..' not in Path(name).parts
    tar.add(here/'field/images'/name,arcname=name)
 tar.add(here/'field/image_assignments.jsonl',arcname='PlainsZebras/v3-source-frames.jsonl')
program="""import os,pathlib,sys,tarfile,tempfile
root=pathlib.Path('/home/news1/learning to colloborate/bench/CoViewSupplements')
with tempfile.TemporaryDirectory(dir=root,prefix='.stage-v3-') as td:
 base=pathlib.Path(td)
 with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as t:
  for m in t:
   f=pathlib.Path(m.name)
   assert not f.is_absolute() and '..' not in f.parts and f.parts[0]=='PlainsZebras' and m.isfile()
   p=base/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.extractfile(m).read())
 entries=[p for p in base.rglob('*') if p.is_file()]
 for p in entries:
  dest=root/p.relative_to(base)
  if dest.exists() and dest.read_bytes()!=p.read_bytes():raise RuntimeError('Existing asset differs: '+str(dest))
 for p in entries:
  dest=root/p.relative_to(base)
  dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():os.link(p,dest)
 print(len(entries)-1,'new-source photos verified')"""
subprocess.run(['ssh','-S','/tmp/coview-data-v3-nov9','-o','BatchMode=yes','-p','6000','news1@120.25.175.67','python3 -c '+shlex.quote(program)],input=buf.getvalue(),check=True)
