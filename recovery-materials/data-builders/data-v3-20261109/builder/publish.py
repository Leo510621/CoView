"""Write and check a fresh two-split data version in isolation from running training."""
import io,json,shlex,subprocess,tarfile,sys
from datetime import datetime,timezone,timedelta
from pathlib import Path
root=Path(__file__).resolve().parents[1]
earlier=root.parent/'data-multiview-20261109/builder'
project='/home/news1/learning to colloborate/coview'
dest=project+'/datasets/coview-visual-20261109-v3'
ssh=['ssh','-S','/tmp/coview-data-v3-nov9','-o','BatchMode=yes','-p','6000','news1@120.25.175.67']
def run(c,raw=None):return subprocess.run(ssh+[c],input=raw,stdout=subprocess.PIPE,check=True).stdout
def pack(files):
 stream=io.BytesIO()
 with tarfile.open(fileobj=stream,mode='w:gz') as t:
  for f,name in files:t.add(f,arcname=name)
 return stream.getvalue()
out=root/'release'; staging_doc=root/'device-staging.json';q=shlex.quote
if sys.argv[1]=='review':
 if staging_doc.exists():
  stage=json.loads(staging_doc.read_text())['dir'];assert stage.startswith(project+'/datasets/.v3-check-')
 else:
  stage=run('mktemp -d '+q(project+'/datasets/.v3-check-XXXXXXXX')).decode().strip();staging_doc.write_text(json.dumps({'dir':stage,'final':dest}))
 files=[(f,f.name) for f in out.iterdir() if f.is_file()]
 run('tar -xzf - -C '+q(stage),pack(files+[(earlier/'check_device_v2.py','review/read_data.py')]))
 c='cd '+q(project)+' && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=implementation/source/src .venv-verl-v012/bin/python '
 full=json.loads(run(c+q(stage+'/review/read_data.py')+' '+q(stage)))
 maincode='''import json,sys
from pathlib import Path
from collab_vlm.research_plan.data import load_episodes
p=Path(sys.argv[1]);allrows={r.episode_id:r for r in load_episodes(p/'train.jsonl',check_images=False)}
rows=load_episodes(p/'train-main.jsonl',check_images=False)
assert [r.episode_id for r in rows]==json.loads((p/'train-main-schedule.json').read_text())
assert all(allrows[r.episode_id].options==r.options and allrows[r.episode_id].answer==r.answer for r in rows)
from coview_verl.data import read_canonical_manifest, validate_schedule
main_rows=read_canonical_manifest(p/'train-main.jsonl')
balanced=json.loads((p/'train-valmix-schedule.json').read_text())
validated=validate_schedule(main_rows,balanced,expected_visits=len(balanced))
assert list(validated)==balanced
print(json.dumps([len(rows),len(balanced)]))'''
 main,visits=json.loads(run(c+'-c '+q(maincode)+' '+q(stage)))
 result={'full':full,'main_rows_loaded_and_schedule_checked':main,'matched_visits_checked_by_verl_adapter':visits}
 (out/'device-check.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
elif sys.argv[1]=='publish':
 stage=json.loads(staging_doc.read_text())['dir'];assert stage.startswith(project+'/datasets/.v3-check-')
 info=json.loads((out/'device-check.json').read_text())
 assert not info['full']['cross_split_near_candidates'] and not info['full']['within_episode_near_candidates']
 assert info['main_rows_loaded_and_schedule_checked']==len(json.loads((out/'train-main-schedule.json').read_text()))
 run('tar -xzf - -C '+q(stage),pack([(f,f.name) for f in out.iterdir() if f.is_file()]))
 print(run('set -eu\ntest ! -e '+q(dest)+'\nmv -T '+q(stage)+' '+q(dest)+'\ncd '+q(dest)+'\ntest ! -e test.jsonl\nwc -l train.jsonl train-main.jsonl val.jsonl').decode().strip())
 (root/'publication.json').write_text(json.dumps({'published_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),'path':dest,'full':info['full']['production_rows'],'main':info['main_rows_loaded_and_schedule_checked'],'matched_visits':info['matched_visits_checked_by_verl_adapter']},indent=2)+'\n')
