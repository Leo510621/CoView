"""Apply the mm-cache fix to the server source tree (exact, single-occurrence replacements).

argv: source_root backup_dir. Refuses to touch anything if any anchor is missing or repeated.
"""
from pathlib import Path
import shutil
import sys

SRC, BACKUP = Path(sys.argv[1]), Path(sys.argv[2])

EDITS = {
    "src/coview_verl/provenance.py": [
        ("""schedule, inputs and training protocol; only the stage bounds and checkpoint
location may differ, so a resume can never silently continue another run.""",
         """schedule, inputs and training protocol; only the stage bounds, checkpoint
location and declared output-invariant runtime knobs may differ, so a resume can
never silently continue another run."""),
        ("""                 ("actor_rollout_ref", "coview", "driver_pid"))
""",
         """                 ("actor_rollout_ref", "coview", "driver_pid"))
# Engine memoisation knobs a resumed stage may change: a cache hit returns the tensors a
# miss recomputes, so no model input or output depends on them. Each launch records
# their values under "runtime". vLLM 0.11.0's processor cache had to be disabled mid-run
# (expV-l32-full270, step 11): merging one prompt can evict an item that prompt was told
# is cached -> AssertionError "Expected a cached item for mm_hash".
_RUNTIME_FIELDS = (("actor_rollout_ref", "rollout", "engine_kwargs", "vllm", "mm_processor_cache_gb"),)
"""),
        ('''    """The resolved config with only the declared stage fields removed."""
    value = deepcopy(config)
    for path in _STAGE_FIELDS:''',
         '''    """The resolved config with only the declared stage and runtime fields removed."""
    value = deepcopy(config)
    for path in _STAGE_FIELDS + _RUNTIME_FIELDS:'''),
        ('''def _git(source, *args):''',
         '''def runtime_fields(config):
    """The declared runtime knobs this launch sets, by dotted path (absent ones omitted)."""
    found = {}
    for path in _RUNTIME_FIELDS:
        node = config
        for key in path:
            if not isinstance(node, dict) or key not in node:
                break
            node = node[key]
        else:
            found[".".join(path)] = node
    return found


def _git(source, *args):'''),
        ('''                  "resume_from_path": config["trainer"].get("resume_from_path")},
        "seeds":''',
         '''                  "resume_from_path": config["trainer"].get("resume_from_path")},
        "runtime": runtime_fields(config),
        "seeds":'''),
    ],
    "tests/test_run_provenance.py": [
        ('''    def test_changed_schedule_is_refused(self):''',
         '''    def test_resume_may_change_the_declared_runtime_knob_only(self):
        self.config["actor_rollout_ref"]["rollout"]["engine_kwargs"] = {"vllm": {"generation_config": "vllm"}}
        self.launch(self.config)
        resumed = deepcopy(self.config)
        resumed["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["mm_processor_cache_gb"] = 0
        manifest = self.launch(resumed)
        self.assertEqual(manifest["runtime"],
                         {"actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb": 0})
        changed = deepcopy(resumed)
        changed["actor_rollout_ref"]["rollout"]["enable_prefix_caching"] = False
        with self.assertRaisesRegex(ValueError, "training_protocol"):
            self.launch(changed)

    def test_changed_schedule_is_refused(self):'''),
    ],
    "src/coview_verl/config.py": [
        ('''            "skip_mm_profiling": vllm["skip_mm_profiling"],
        },''',
         '''            "skip_mm_profiling": vllm["skip_mm_profiling"],
            # vLLM 0.11.0's processor cache can evict, while merging one prompt, an
            # item it reported cached for that prompt (multimodal/processing.py
            # _merge_mm_kwargs) -> AssertionError "Expected a cached item for mm_hash".
            # 0 disables both mirrored caches; prefix caching still content-hashes.
            "mm_processor_cache_gb": 0,
        },'''),
    ],
    "tests/test_verl_config.py": [
        ('''        self.assertFalse(engine["mm_processor_kwargs"]["use_fast"])
''',
         '''        self.assertFalse(engine["mm_processor_kwargs"]["use_fast"])
        self.assertEqual(engine["mm_processor_cache_gb"], 0)
'''),
    ],
}

texts = {}
for name, edits in EDITS.items():
    text = (SRC / name).read_text()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"anchor found {text.count(old)} times in {name}: {old[:60]!r}")
        text = text.replace(old, new)
    texts[name] = text
BACKUP.mkdir(parents=True, exist_ok=True)
for name, text in texts.items():
    target = BACKUP / name.replace("/", "__")
    if not target.exists():
        shutil.copy2(SRC / name, target)
    (SRC / name).write_text(text)
    print("patched", name)
