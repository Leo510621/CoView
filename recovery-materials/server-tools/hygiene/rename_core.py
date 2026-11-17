#!/usr/bin/env python3
"""Mechanical rename api_pipeline -> coview_core inside one source tree.

usage: rename_core.py <source-root> [--dry-run] [--shim]

Moves src/api_pipeline to src/coview_core and rewrites every whole-word
`api_pipeline` in the tree's text files (src, tests, tools, configs, README.md,
pyproject.toml). history/ is left alone: it records what the code was.
--shim additionally writes src/api_pipeline/{__init__,vllm_vision_worker}.py so
run roots whose verl-config.yaml names api_pipeline.vllm_vision_worker still load.
Refuses to run twice; prints every file it changes.
"""
import re
import shutil
import sys
from pathlib import Path

OLD, NEW = "api_pipeline", "coview_core"
WORD = re.compile(r"\b%s\b" % OLD)
SCOPES = ("src", "tests", "tools", "configs")
FILES = ("README.md", "pyproject.toml")
SUFFIXES = {".py", ".md", ".toml", ".json", ".yaml", ".yml", ".sh", ".txt", ".cfg", ".ini"}
SHIM_INIT = '"""Compatibility alias: the package is coview_core; old run roots name this path."""\n'
SHIM_WORKER = ('"""Compatibility alias for verl-config.yaml worker_cls written before the rename."""\n'
               "from coview_core.vllm_vision_worker import QwenVisionFlashWorker  # noqa: F401\n")


def text_files(root):
    for scope in SCOPES:
        for path in sorted((root / scope).rglob("*")):
            if path.is_file() and path.suffix in SUFFIXES and "__pycache__" not in path.parts:
                yield path
    for name in FILES:
        if (root / name).is_file():
            yield root / name


def main():
    root = Path(sys.argv[1]).resolve()
    dry, shim = "--dry-run" in sys.argv, "--shim" in sys.argv
    old_dir, new_dir = root / "src" / OLD, root / "src" / NEW
    if new_dir.exists() or not old_dir.is_dir():
        sys.exit(f"refusing: expected {old_dir} and no {new_dir}")
    if not dry:
        shutil.move(str(old_dir), str(new_dir))
        for cache in new_dir.rglob("__pycache__"):
            shutil.rmtree(cache)
    changed = total = 0
    for path in text_files(root):
        source = path.read_text(encoding="utf-8")
        count = len(WORD.findall(source))
        if not count:
            continue
        changed, total = changed + 1, total + count
        print(f"{count:4d}  {path.relative_to(root)}")
        if not dry:
            path.write_text(WORD.sub(NEW, source), encoding="utf-8")
    if shim and not dry:
        old_dir.mkdir()
        (old_dir / "__init__.py").write_text(SHIM_INIT)
        (old_dir / "vllm_vision_worker.py").write_text(SHIM_WORKER)
        print("shim  src/api_pipeline/{__init__,vllm_vision_worker}.py")
    print(f"{'would rewrite' if dry else 'rewrote'} {total} occurrences in {changed} files"
          + ("" if dry else f"; moved src/{OLD} -> src/{NEW}"))


if __name__ == "__main__":
    main()
