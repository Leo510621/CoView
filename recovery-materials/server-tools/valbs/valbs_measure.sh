#!/usr/bin/env bash
# usage: valbs_measure.sh <k> [<k> ...]
# One val-only pass per data.val_batch_size value, run one after another, each in
# its own root under runs/phase2/valbs-20261111/, launched through run_ctl.sh (same
# environment as production). GPU0/GPU1 memory is sampled every 0.5 s, host RAM every 2 s.
set -uo pipefail
C="/home/news1/learning to colloborate/coview"; P="$C/runs/phase2"
PY=/home/news1/.venv-coview-verl-v012/bin/python
H=/home/news1/selector32b/valbs-20261111; CTL=/home/news1/selector32b/harden-20261111/run_ctl.sh
ST=$H/status.log
note() { echo "$(date -Iseconds) $*" >> "$ST"; }
# Count with wc, not grep -q: under pipefail an early grep -q exit SIGPIPEs the
# upstream grep and the pipeline reads as "not running".
alive() { [ "$(ps -eo args | grep -F -- "coview_verl.main --config $1/" | grep -v grep | wc -l)" -gt 0 ]; }
any_driver() { [ "$(ps -eo args | grep -F -- "coview_verl.main --config" | grep -v grep | wc -l)" -gt 0 ]; }
note "driver pid $$ for: $*"
for k in "$@"; do
  name=valbs-20261111/bs-$(printf %02d "$k"); R="$P/$name"
  if any_driver || [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 1000 ]; then
    note "bs=$k refused: another CoView driver is running or GPU0 is not idle; stopping"; break
  fi
  "$PY" "$H/make_valbs_config.py" "$k" >> "$ST" 2>&1 || { note "bs=$k setup FAILED"; continue; }
  nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 500 > "$R/gpu-samples.csv" 2>/dev/null &
  smi=$!
  ( while true; do echo "$(date +%s.%N) $(free -m | awk 'NR==2 {print $3}')"; sleep 2; done ) > "$R/host-mem.txt" &
  hm=$!
  t0=$(date +%s)
  if ! bash "$CTL" launch "$name" >> "$ST" 2>&1; then
    note "bs=$k launch FAILED"; kill $smi $hm 2>/dev/null; continue
  fi
  sleep 30
  while alive "$R"; do
    if [ $(( $(date +%s) - t0 )) -gt 4500 ]; then note "bs=$k exceeded 75 min, killing"; bash "$CTL" kill "$name" >> "$ST" 2>&1; break; fi
    sleep 10
  done
  t1=$(date +%s)
  u=99999
  for i in $(seq 1 36); do
    u=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1000 ] && break; sleep 5
  done
  kill $smi $hm 2>/dev/null
  note "bs=$k exited launch_to_exit_s=$((t1 - t0)) gpu0_after=${u}MiB validation=[$(ls "$R/validation" 2>/dev/null | tr '\n' ' ')] stage_failure=$([ -f "$R/stage-failure.json" ] && echo yes || echo no)"
  if [ "$u" -ge 1000 ]; then note "GPU0 did not drain; stopping the sequence"; break; fi
done
note "ALL DONE"
