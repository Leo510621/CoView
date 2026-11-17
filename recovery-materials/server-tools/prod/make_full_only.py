"""Derive the full run and its 3-step measurement gate from the full282 template.

usage: make_full_only.py <full-run-name>   (full run only; same make() as make_harden_configs.py)

Full run: the canonical bundle schedule, validation every 40 steps.
Gate: the same configuration, but its visit list moves canonical steps 51-52 to
positions 2-3 (a permutation of all visits, so the dataset checks still hold)
and it stops after 3 steps, so one local and two mixed steps are measured, with
one validation pass after step 3.
"""
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf, open_dict

C = Path("/home/news1/learning to colloborate/coview")
TEMPLATE = C / "runs/phase2/expV-l32-full282"
BUNDLE = C / "data-v3-curriculum"
B = 16
schedule = json.loads((BUNDLE / "train-schedule.json").read_text())
report = json.loads((BUNDLE / "schedule-report.json").read_text())
assert report["valid"] and report["total_visits"] == len(schedule) and len(schedule) % B == 0
STEPS = len(schedule) // B


def make(run, total, visits, test_freq, note):
    out = C / "runs/phase2" / run
    out.mkdir(parents=True, exist_ok=False)
    schedule_path = BUNDLE / "train-schedule.json"
    if visits != schedule:
        schedule_path = out / "train-schedule-gate.json"
        schedule_path.write_text(json.dumps(visits, ensure_ascii=False, indent=2) + "\n")
    cfg = OmegaConf.load(TEMPLATE / "verl-config.yaml")
    cfg.trainer.total_training_steps = total
    cfg.actor_rollout_ref.actor.optim.total_training_steps = total
    cfg.trainer.test_freq = test_freq
    cfg.data.coview_train_schedule = str(schedule_path)
    cfg.data.coview_expected_train_visits = len(visits)
    co = cfg.actor_rollout_ref.coview
    with open_dict(co):
        co.pop("old_log_prob_anchor", None)          # removed option; fused is the only path
        co.enable_validation = True
    co.config_path, co.output_root = str(out / "method-config.json"), str(out)
    cfg.trainer.rollout_data_dir = str(out / "official-rollout-records")
    cfg.trainer.validation_data_dir = str(out / "official-validation-records")
    cfg.trainer.default_local_dir = str(out / "checkpoints")
    cfg.trainer.resume_mode, cfg.trainer.resume_from_path = "disable", None
    method = json.loads((TEMPLATE / "method-config.json").read_text())
    method["output_root"] = str(out)
    method["training"]["max_updates"] = STEPS
    method["training"]["train_schedule"] = visits
    method["provider_history"] = [{"from_step": 0, "backend": "local_vllm", "model": "qwen32b", "note": note}]
    assert method["selector_backend"] == "local_vllm"
    (out / "method-config.json").write_text(json.dumps(method, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    OmegaConf.save(cfg, out / "verl-config.yaml", resolve=True)
    return str(out)


full_run = sys.argv[1]
print(make(full_run, STEPS, schedule, 40,
           f"full 1408-question set; 1920x1088 letterbox frame; {STEPS}-step schedule seed {report['seed']}"))
