#!/usr/bin/env python3
"""Selector request phases and an ESTIMATE of preemption recompute, between two /metrics snapshots.

  selector_waste.py <metrics-before.txt> <metrics-after.txt>

vLLM 0.11 counts a request's prompt once (at its first token), so recomputation after a
RECOMPUTE preemption is not in any counter. Estimate: each preemption re-prefills the
prompt plus about half the reply, priced at this window's measured prefill rate.
"""
import datetime as dt
import sys


def snap(path):
    lines = open(path).read().split("\n")
    out = {"at": float(lines[0])}
    for line in lines[1:]:
        if line.startswith("vllm:"):
            key, value = line.rsplit(" ", 1)
            out[key] = out.get(key, 0.0) + float(value)
    return out


before, after = snap(sys.argv[1]), snap(sys.argv[2])
d = lambda k: after.get(k, 0) - before.get(k, 0)
n = d("vllm:request_success_total")
pre = d("vllm:num_preemptions_total")
prompt, gen = d("vllm:prompt_tokens_total") / n, d("vllm:generation_tokens_total") / n
mean = {k: d(f"vllm:request_{k}_time_seconds_sum") / d(f"vllm:request_{k}_time_seconds_count")
        for k in ("queue", "prefill", "decode", "inference")}
rate = prompt / mean["prefill"]
recompute_s = pre * (prompt + gen / 2) / rate
wall = after["at"] - before["at"]
print(f"window {dt.datetime.fromtimestamp(before['at']):%H:%M:%S} -> {dt.datetime.fromtimestamp(after['at']):%H:%M:%S}"
      f" ({wall / 60:.1f} min): {n:.0f} requests, {pre:.0f} preemptions ({pre / n:.0%})")
print(f"per request: prompt {prompt:.0f} tok, reply {gen:.0f} tok; queue {mean['queue']:.2f} s, "
      f"prefill {mean['prefill']:.2f} s, decode {mean['decode']:.2f} s (decode {mean['decode'] / mean['inference']:.0%} of inference)")
print(f"ESTIMATED recompute: {recompute_s:.0f} s of prefill-equivalent time in the window "
      f"({recompute_s / n:.2f} s per request) at {rate:.0f} prompt tok/s")
