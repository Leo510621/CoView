"""Rebuild <run>/verl-config.yaml as the run's first-launch snapshot + mm_processor_cache_gb: 0.

Proves with the patched provenance code that the result keeps the ledger's
training_protocol_sha256, i.e. the resume is accepted and nothing else changed.
argv: run_root backup_dir
"""
import json
from pathlib import Path
import shutil
import sys

from omegaconf import OmegaConf
from coview_verl.provenance import runtime_fields, sha256_json, training_protocol

root, backup = Path(sys.argv[1]), Path(sys.argv[2])
first = json.loads((root / "provenance.jsonl").read_text().splitlines()[0])
snapshot = Path(first["snapshot"]) / "verl-config.yaml"
current = root / "verl-config.yaml"
backup.mkdir(parents=True, exist_ok=True)
if not (backup / "verl-config.yaml.user-edit-0415").exists():
    shutil.copy2(current, backup / "verl-config.yaml.user-edit-0415")

lines = snapshot.read_text().splitlines(keepends=True)
anchor = "        skip_mm_profiling: true\n"
if lines.count(anchor) != 1 or lines[:lines.index(anchor)][::-1].index("      vllm:\n") > 40:
    sys.exit("engine_kwargs.vllm anchor not found exactly once")
lines.insert(lines.index(anchor) + 1, "        mm_processor_cache_gb: 0\n")
current.write_text("".join(lines))

new = OmegaConf.to_container(OmegaConf.load(current), resolve=True)
old = OmegaConf.to_container(OmegaConf.load(snapshot), resolve=True)
rollout = new["actor_rollout_ref"]["rollout"]
assert rollout["engine_kwargs"]["vllm"]["mm_processor_cache_gb"] == 0
assert rollout["enable_prefix_caching"] is True and new["trainer"]["resume_mode"] == "disable"
print("runtime fields:", runtime_fields(new))
print("ledger protocol sha    :", first["training_protocol_sha256"])
print("snapshot, patched code :", sha256_json(training_protocol(old)))
print("new base, patched code :", sha256_json(training_protocol(new)))
assert sha256_json(training_protocol(new)) == sha256_json(training_protocol(old)) == first["training_protocol_sha256"]
print("OK: base config = first-launch snapshot + mm_processor_cache_gb: 0; protocol hash unchanged")
