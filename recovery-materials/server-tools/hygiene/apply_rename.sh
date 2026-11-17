#!/bin/bash
# One-shot apply of the api_pipeline -> coview_core rename verified in /home/news1/scratch/rename-coview-core
# (renamed/source: 333 passed). Run ONLY when no driver and no supervisor is running, i.e. after
# expV-l32-full270 and any evaluation launched from its run root have finished.
# usage: apply_rename.sh [--shim]      (COVIEW_SOURCE overrides the tree, for tests)
#   --shim keeps src/api_pipeline/{__init__,vllm_vision_worker}.py so the 13 run roots whose
#          verl-config.yaml names api_pipeline.vllm_vision_worker.QwenVisionFlashWorker stay relaunchable.
set -eu
S="${COVIEW_SOURCE:-/home/news1/learning to colloborate/coview/implementation/source}"
W=/home/news1/scratch/rename-coview-core; P=/home/news1/.venv-coview-verl-v012/bin/python
# Fail closed: no process list, no rename. (pgrep is not installed on this host.)
procs=$(ps -eo args=) || { echo "cannot list processes; refusing" >&2; exit 1; }
[ -n "$procs" ] || { echo "empty process list; refusing" >&2; exit 1; }
case "$procs" in *"coview_verl.main --config"*) echo "a coview_verl.main driver is running; refusing" >&2; exit 1;; esac
case "$procs" in *"supervise.py"*) echo "a supervisor is running and could restart a driver mid-rename; refusing" >&2; exit 1;; esac
cd "$S"
# The tree must rename exactly as the verified copy did; otherwise redo the scratch run and tests.
if ! diff <("$P" -I "$W/rename_core.py" "$S" --dry-run) "$W/rename-expected.txt"; then
  echo "tree differs from the verified one; re-run the scratch rename and tests first" >&2; exit 1
fi
B="$W/backup-pre-rename-$(date +%Y%m%d-%H%M%S).tar"
tar -cf "$B" --exclude=__pycache__ src tests tools configs README.md pyproject.toml
"$P" -I "$W/rename_core.py" "$S" "$@"
if ! env PYTHONPATH= CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$P" -m pytest -q -p no:cacheprovider tests; then
  echo "tests failed; revert with: cd \"$S\" && rm -rf src/coview_core src/api_pipeline && tar -xf \"$B\"" >&2; exit 1
fi
echo "renamed; backup $B"
