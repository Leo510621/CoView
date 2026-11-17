R="/home/news1/learning to colloborate/coview/runs/phase2/expV-l32-full270"
nice -n 19 ionice -c2 -n7 timeout 150 python3 - "$R" <<'PY'
import json, glob, sys, collections, statistics, os
R = sys.argv[1]
for w in sorted(glob.glob(R + "/selector-api/workers/*")):
    st = collections.Counter(); att = collections.Counter(); err = collections.Counter(); secs = []; ct = []; esc = 0
    for line in open(w + "/calls.jsonl"):
        r = json.loads(line); st[r["status"]] += 1; att[r["attempts"]] += 1; secs.append(r["seconds"])
        if r.get("last_error"): err[r["last_error"][:60]] += 1
        if r.get("escalated_max_tokens"): esc += 1
        if r.get("completion_tokens"): ct.append(r["completion_tokens"])
    secs.sort(); ct.sort()
    print(os.path.basename(w), dict(st), "attempts", dict(att), "errors", dict(err), "escalated", esc,
          "sec p50/p95/max %.1f/%.1f/%.1f" % (secs[len(secs)//2], secs[int(len(secs)*.95)], secs[-1]),
          "completion p50/p99/max", ct[len(ct)//2], ct[int(len(ct)*.99)], ct[-1],
          "failed-response files", len(glob.glob(w + "/calls/*/failed-response.json")))
w = sorted(glob.glob(R + "/selector-api/workers/*"), key=os.path.getmtime)[-1]
for f in sorted(glob.glob(w + "/calls/*/response.json"))[-400::40]:
    r = json.load(open(f)); c = r["choices"][0]
    print(os.path.basename(os.path.dirname(f))[:60], c["finish_reason"], c["message"]["content"][:230].replace("\n", " "))
PY
V=/home/news1/anaconda3/envs/verl/lib/python3.12/site-packages/vllm
echo "== awq threshold"; grep -n "FP16_MATMUL_HEURISTIC\|awq_gemm\|awq_dequantize" $V/model_executor/layers/quantization/awq.py | head
echo "== engine cfg"; grep -m1 "Initializing a V1 LLM engine" /home/news1/selector32b/serve-harden-20261111.log | grep -o "enable_prefix_caching=[A-Za-z]*\|chunked_prefill_enabled=[A-Za-z]*\|seed=[0-9A-Za-z]*\|mm_processor_cache[^,]*\|structured_outputs_config=[^)]*)\|guided_decoding[^,]*"
grep -m3 -i "xgrammar\|structured output\|guidance" /home/news1/selector32b/serve-harden-20261111.log | cut -c1-250
echo "== supervisor selector"; grep -n -i "8001\|selector\|health" /home/news1/selector32b/mmfix-20261112/supervise.py | head
echo "== unavailable row"; grep -l '"counterfactual_status": "unavailable"' "$R"/rollouts/step-0000{34,35,36,37,38,39,40,41}*/trajectories.jsonl 2>/dev/null | head -2
cat /proc/pressure/io
