import json
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1];work=root/'release'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def counter(rows):
 ans={}
 for i in range(5):
  part=[r for r in rows if (r['annotations']['needs_collaboration'] and len(r['collaborators'])>=2 if i==4 else (0 if not r['annotations']['needs_collaboration'] else len(r['collaborators']))==i)]
  ans['multi' if i==4 else str(i)]={'n':len(part),'ABCD':[sum(r['answer']==c for r in part) for c in 'ABCD'],'distinct_wordings':len({r['question'] for r in part})}
 return ans
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
tab={s:counter(read(work/(f+'.jsonl'))) for s,f in [('TRAIN','train'),('自然语言主训练','train-main'),('VAL','val')]}
new=read(root/'multi/pool.jsonl')+read(root/'field/pool.jsonl')
gt=json.loads((work/'device-check.json').read_text());vm=json.loads((work/'valmix-summary.json').read_text())
regs=read(work/'public-input-controls.jsonl')
controls=Counter(r['protocol'] for r in regs)
sg=json.loads((root/'single/verification.json').read_text())
summary={'distribution':tab,'new_multi':{'rows':len(new),'unique_new_pool_questions':len({r['question'] for r in new}),'source_breakdown':{'native_Sim3':len(read(root/'multi/pool.jsonl')),'real_PlainsZebras':len(read(root/'field/pool.jsonl'))}},'v2_proxy':{'given_predictions':80,'right':71,'confirmed_direct_case':'coview-visual-val-00017'},'single_replacements':sg,'registered_controls':controls,'matched_training_visits':vm,'device':gt}
write(work/'release-summary.json',summary)
lines=['# CoView v3 · 自然语言取证','',
'服务器独立路径 /home/news1/learning to colloborate/coview/datasets/coview-visual-20261109-v3。','',
'train-main.jsonl、train-main-schedule.json 是自然语言主训练题和顺序，val.jsonl 是统一验证集。完整题库保留在 train.jsonl，完整顺序为 train-schedule.json。coordinate-practice-ids.json 列出可用于早期定位练习的题目。','',
'| 数据 | 本地可答 | 单候选协作 | 双候选协作 | 三候选协作 | 多候选不同题干 |','|---|---:|---:|---:|---:|---:|']
for s,d in tab.items():lines.append('| '+s+' | '+' | '.join(str(d[str(i)]['n']) for i in range(4))+' | '+str(d['multi']['distinct_wordings'])+' |')
lines.extend(['','每个集合的每种任务类别中，A/B/C/D 均精确均分。主训练集合按验证集的协作题构成选取，单候选与多候选之比是 1:5。每题仅访问一次，受控对照整组保留，顺序按难度递增。本地题占比另行列出。完整题库继续提供定位坐标练习。','',
f'若希望四类任务的实际训练曝光也与 VAL 精确匹配，使用 train-main.jsonl 搭配 train-valmix-schedule.json。{vm["unique_questions"]} 道真实题共访问 {vm["training_visits"]} 次，包含 {vm["additional_visits"]} 次重复访问，训练题数单独统计。四类任务配比按 VAL 的 32:8:36:4 生成。生产 CoView/verl 的 validate_schedule 已读取这份访问表。数据配置中 coview_expected_counts.train 应取实际主训练题数，coview_expected_train_visits 应取访问次数。','',
'## 问法和证据','',
'v2 的 88 道单车轴向题中，有 80 道可用公开道路描述预测方向，其中 71 道与车辆轴向相符。v3 用逐图复核的地标事实替换这 88 道以及 30 道双车轴向比较题。改动沿用题目 ID，旧题、原答案、旧视角以及更换时刻的情况有逐行记录。部分本地定位练习仍在完整题库，同一张照片的相关相机说明已统一。','',
'验证 00017 的旧说明直接说出铁轨位于左侧，已删除该位置提示。四道原验证题换成具体照片中的车辆颜色、屋顶颜色或阴影形状。比较两个模型时，应让它们使用同一份 v3 验证清单。','',
f'新增多候选 {len(new)} 道。一组肯尼亚实拍固定本地 UAV1 和候选 UAV2、UAV3：问路口横向标线要请求 UAV2，问轮痕间的动物位置要请求 UAV3。同步帧与证据字段保存在私有评分清单。','',
f'登记了 {sum(n for k,n in controls.items() if k!="same_question_across_frames")} 组同照片换问题、{controls["same_question_across_frames"]} 组同问法换帧的对照。每组题目 ID 与菜单见 public-input-controls.jsonl。','',
f'原图、场景、时刻及上游题 ID 隔离见 verification.json。服务器实际解码 {gt["full"]["decoded_unique_source_photos"]} 张照片，读取全部主训练和验证清单。本版没有执行参数更新或模型评测。36 道双候选验证题中，一题对应 2.78 个百分点。',''])
(work/'README.md').write_text('\n'.join(lines))
