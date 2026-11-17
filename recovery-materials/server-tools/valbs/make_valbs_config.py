"""Derive one val-only measurement root from the production full270 configs.

usage: make_valbs_config.py <val_batch_size> [out_dir]

The root restores expV-l32-gate global_step_3 (whose in-process batch-1 pass is
the reference: 43/80) and runs one validation pass, then exits (val_only).
Only these fields differ from expV-l32-full270: data.val_batch_size, the val-only
switches, the restore point, the run-root paths and the logging name.
"""
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

C = Path("/home/news1/learning to colloborate/coview")
P = C / "runs/phase2"
SRC = P / "expV-l32-full270"
CKPT = P / "expV-l32-gate/checkpoints/global_step_3"

k = int(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else P / "valbs-20261111" / f"bs-{k:02d}"
out.mkdir(parents=True, exist_ok=False)
assert (CKPT / "data.pt").is_file()

base = OmegaConf.load(SRC / "verl-config.yaml")
cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
cfg.data.val_batch_size = k
cfg.trainer.val_before_train = True
cfg.trainer.val_only = True
cfg.trainer.resume_mode, cfg.trainer.resume_from_path = "resume_path", str(CKPT)
cfg.trainer.default_local_dir = str(out / "checkpoints")
cfg.trainer.rollout_data_dir = str(out / "official-rollout-records")
cfg.trainer.validation_data_dir = str(out / "official-validation-records")
cfg.trainer.experiment_name = f"valbs-bs{k:02d}"     # keeps tensorboard_log/ apart from production
co = cfg.actor_rollout_ref.coview
assert co.enable_validation
co.config_path, co.output_root = str(out / "method-config.json"), str(out)
method = json.loads((SRC / "method-config.json").read_text())
method["output_root"] = str(out)
(out / "method-config.json").write_text(json.dumps(method, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
OmegaConf.save(cfg, out / "verl-config.yaml", resolve=True)


def flat(d, prefix=""):
    for key, value in d.items():
        if isinstance(value, dict):
            yield from flat(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


a = dict(flat(OmegaConf.to_container(base, resolve=True)))
b = dict(flat(OmegaConf.to_container(OmegaConf.load(out / "verl-config.yaml"), resolve=True)))
changed = sorted(key for key in a.keys() | b.keys() if a.get(key, "<absent>") != b.get(key, "<absent>"))
print(json.dumps({"root": str(out), "changed_vs_full270": {key: [a.get(key, "<absent>"), b.get(key, "<absent>")]
                                                           for key in changed}}, ensure_ascii=False))
