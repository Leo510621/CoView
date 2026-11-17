#!/usr/bin/env bash
# usage: watch.sh <end-epoch>   -- log-only watch of the production run expV-l32-full270.
# Every 10 s: host used/available RAM, swap used, GPU0/GPU1 memory -> samples.txt.
# Any other coview_verl.main driver under runs/phase2/ is logged to foreign.log (never killed:
# preemption is a defensive change that needs the user's approval).
P="/home/news1/learning to colloborate/coview/runs/phase2"; PROD="$P/expV-l32-full270/"
H=/home/news1/selector32b/prod-20261112; END=$1
echo "# epoch host_used_MiB host_avail_MiB swap_used_MiB gpu0_MiB gpu1_MiB prod_driver" >> "$H/samples.txt"
while [ "$(date +%s)" -lt "$END" ]; do
  prod=$(ps -eo pid=,args= | grep -F -- "coview_verl.main --config $PROD" | grep -v grep | awk '{print $1}' | head -1)
  echo "$(date +%s) $(free -m | awk 'NR==2{printf "%s %s ", $3, $7} NR==3{printf "%s ", $3}')$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')${prod:-NONE}" >> "$H/samples.txt"
  ps -eo pid=,lstart=,args= | grep -F -- "coview_verl.main --config $P/" | grep -v grep | grep -vF -- "$PROD" \
    | while read -r line; do grep -qxF -- "$line" "$H/foreign.log" 2>/dev/null || echo "$line" >> "$H/foreign.log"; done
  sleep 10
done
