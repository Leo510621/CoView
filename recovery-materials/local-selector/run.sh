#!/bin/bash
# One entry point: start the local selector, verify it, replay real payloads, report.
# Usage: bash run.sh [n_cases] [model_dir]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
N=${1:-20}
MODEL=${2:-/home/news1/learning to colloborate/models/Qwen2.5-VL-32B-Instruct-AWQ}
PORT=${PORT:-8001}
LOG=/tmp/selector-$(date +%m%d-%H%M).log

say() { printf '\n=== %s ===\n' "$*"; }

say "GPU state"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  say "selector already up on :${PORT}"
else
  say "starting selector"
  MODEL="$MODEL" PORT="$PORT" setsid nohup bash "$HERE/serve.sh" > "$LOG" 2>&1 < /dev/null &
  printf 'log: %s\n' "$LOG"
  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      say "selector ready after ${i}0s"; break
    fi
    if ! ps -eo args | grep -q "[v]llm.entrypoints.openai.api_server"; then
      say "selector died; tail of log"; tail -30 "$LOG"; exit 1
    fi
    sleep 10
    if [ "$i" = 120 ]; then say "timeout"; tail -30 "$LOG"; exit 1; fi
  done
fi

say "replay ${N} recorded payloads"
cd "$HERE"
/home/news1/.venv-coview-verl-v012/bin/python replay.py "http://127.0.0.1:${PORT}/v1" qwen32b "$N"
