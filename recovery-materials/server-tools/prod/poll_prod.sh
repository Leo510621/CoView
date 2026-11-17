#!/bin/bash
# usage: poll_prod.sh <interval_s> <stop-regex>  -- one SSH per poll on expV-l32-full270; prints one
# summary line per poll and exits when the driver is gone or <stop-regex> matches the summary.
IV=$1; STOP=$2; OUT=/home/graduate/tools/coview/prod/poll.log
while true; do
  s=$(timeout 100 /home/graduate/tools/r.sh -s 2>&1 <<'EOR'
R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
d=$(ps -eo pid,args | grep "coview_verl.main --config $R/" | grep -v grep | awk '{print $1}' | head -1)
ev=$(grep -o '"event": "[a-z_]*"' "$R/trainer-events.jsonl" "$R/framework.jsonl" 2>/dev/null | sed 's/.*"event": "//; s/"//' | grep -E "worker_initialized|official_fresh_model_ready|official_checkpoint_complete|official_restore_complete|complete_rollout_batch|actual_optimizer_update|zero_variance_batch_skipped|official_validation_finished|checkpoint_retention_complete" | sort | uniq -c | awk '{printf "%s=%s ", $2, $1}')
st=$(grep -c "step:[0-9]* - " "$R/train.log" 2>/dev/null); last=$(grep -o "step:[0-9]* - .*" "$R/train.log" 2>/dev/null | tail -1 | grep -o "step:[0-9]*\|timing_s/step:[0-9.]*" | tr '\n' ' ')
ck=$(ls "$R/checkpoints" 2>/dev/null | grep global_step | tr '\n' ',')
err=$(grep -E "Traceback|RuntimeError|OutOfMemory|Killed|Error:" "$R/train.log" 2>/dev/null | grep -v "Warning\|_recursion_count" | tail -1 | cut -c1-160)
sf=$([ -f "$R/stage-failure.json" ] && grep -o '"error_type": "[^"]*"' "$R/stage-failure.json")
sup=$(ps -eo args | grep -q "[s]upervise.py" && echo alive || echo DEAD)
sup="$sup/$(python3 -c "import json; s=json.load(open('$R/supervisor/status.json')); d=s.get('dependency') or {}; print(s['state'], 'restarts', s['restarts_used'], 'selErr', d.get('selector_errors'), 'worstRetr', d.get('worst_retrieval_s'))" 2>/dev/null)$([ -f "$R/SUPERVISOR-STOPPED.json" ] && echo ' STOPPED')"
echo "$(date +%H:%M:%S) driver=${d:-NONE} gpu0=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)MiB host_avail=$(free -m | awk 'NR==2{print $7}')MiB steps=$st [$last] ckpt=[$ck] events: $ev sup=[$sup] ${sf:+FAIL:$sf} ${err:+ERR:$err} foreign=$(wc -l < /home/news1/selector32b/prod-20261112/foreign.log 2>/dev/null || echo 0)"
EOR
)
  echo "$s" >> "$OUT"; echo "$s"
  echo "$s" | grep -q "driver=NONE" && exit 0
  [ -n "$STOP" ] && echo "$s" | grep -qE "$STOP" && exit 0
  sleep "$IV"
done
