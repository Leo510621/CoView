#!/bin/bash
# One SSH: one-line state of the supervised expV-l32-full270 resume.
timeout 90 /home/graduate/tools/r.sh -s 2>&1 <<'EOR' | tail -1
R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
M=/home/news1/selector32b/mmfix-20261112
L=$(ls -t "$R"/train-resume-*.log 2>/dev/null | head -1)
d=$(ps -eo pid,args | grep "coview_verl.main --config $R/" | grep -v grep | awk '{print $1}' | head -1)
s=$(ps -eo pid,args | grep "supervise.py expV-l32-full270" | grep -v grep | awk '{print $1}' | head -1)
steps=$(grep -o "step:[0-9]* - .*" "$L" 2>/dev/null | grep -o "^step:[0-9]*\|timing_s/step:[0-9.]*\|timing_s/gen:[0-9.]*" | paste -sd' ' | tail -c 400)
ev=$(grep -o '"event": "[a-z_]*"' "$R/trainer-events.jsonl" 2>/dev/null | tail -1)
sup=$(tail -1 "$R/supervisor/events.jsonl" 2>/dev/null | grep -o '"event": "[a-z_]*"')
fz=$([ -s $M/forensics.out ] && grep -c . $M/forensics.out)
err=$(grep -E "Traceback|Error: |Expected a cached" "$L" 2>/dev/null | grep -v "Warning\|_recursion_count\|FutureWarning" | tail -1 | cut -c1-140)
echo "$(date +%H:%M) driver=${d:-NONE} sup=${s:-NONE} gpu0=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) avail=$(free -m | awk 'NR==2{print $7}') last_ev=[$ev] sup_ev=[$sup] forensics_lines=${fz:-0} steps=[$steps] ${err:+ERR:$err}"
EOR
