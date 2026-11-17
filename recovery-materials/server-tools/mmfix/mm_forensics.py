"""Replay expV-l32-full270 steps 1..11 through a model of vLLM 0.11.0's P0 processor cache.

Requests come from each step's rollouts/*/debug.jsonl (planner and answer prompts, in
the order their inputs were prepared), images from the recorded PNG artifacts, item
sizes from the recorded image_grid_thw (pixel_values [patches, 1176] fp32 + thw int64[3],
the same bytes MultiModalCache.get_item_size reports). The cache model is the installed
one's semantics: is_cached() snapshot, then per item get() (touch) or insert with LRU
eviction until the new item fits, capacity 4 GiB.
argv: rollouts_dir
"""
from collections import OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

CAPACITY = 4 * (1 << 30)
digests = {}


def key(path):
    if path not in digests:
        with Image.open(path) as img:
            img = img.convert("RGB")
            digests[path] = hashlib.sha1(repr(img.size).encode() + img.tobytes()).hexdigest()
    return digests[path]


def images(messages):
    out = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            out += [part["image"]["artifact"] for part in content if part.get("type") == "image"]
    return out


def grids(record):
    flat = record["input"]["image_grid_thw"]["preview"]
    return [flat[i] * flat[i + 1] * flat[i + 2] for i in range(0, len(flat), 3)]


requests, failed = [], []
for step_dir in sorted(Path(sys.argv[1]).glob("step-*")):
    step = int(step_dir.name.split("-")[1])
    rows = defaultdict(dict)
    for line in (step_dir / "debug.jsonl").open():
        r = json.loads(line)
        rows[r["rollout_id"]][r["tag"]] = r
    for rid, tags in rows.items():
        for kind, prep, msgs in (("planner", "debug_planner_processed_inputs", "debug_request"),
                                 ("answer", "debug_answer_processed_inputs", "debug_answer")):
            if prep not in tags:
                continue
            if msgs not in tags:
                failed.append((step, rid, kind, tags[prep]["time_utc"], grids(tags[prep])))
                continue
            paths = images(tags[msgs]["input"]["messages"])
            sizes = [p * 1176 * 4 + 24 for p in grids(tags[prep])]
            if len(paths) != len(sizes):
                raise SystemExit(f"{rid} {kind}: {len(paths)} images vs {len(sizes)} grids")
            requests.append((tags[prep]["time_utc"], step, rid, kind, list(zip(map(key, paths), sizes))))
requests.sort()

cache, used = OrderedDict(), 0
per = defaultdict(lambda: defaultdict(int))
first_full = None
for at, step, rid, kind, items in requests:
    s = per[step]
    s["requests"] += 1
    checked = [k in cache for k, _ in items]
    rank = {k: i for i, k in enumerate(cache)}            # 0 = least recently used
    if len(items) > 1 and any(checked[i] and not checked[0] for i in range(1, len(items))):
        s["new_item_before_cached_item"] += 1
        hit = next(i for i in range(1, len(items)) if checked[i])
        s["min_lru_rank_of_such_hits"] = min(s.get("min_lru_rank_of_such_hits", 10 ** 9), rank[items[hit][0]])
    for (k, size), was in zip(items, checked):
        if k in cache:
            cache.move_to_end(k)
            s["hits"] += 1
        elif was:
            s["SIMULATED_ASSERTION"] += 1
            print(f"ASSERT step {step} {rid} {kind} at {at}")
        else:
            while used + size > CAPACITY:
                _, gone = cache.popitem(last=False)
                used -= gone
                s["evictions"] += 1
            cache[k], used = size, used + size
            s["misses"] += 1
            s["inserted_MB"] += size / 1e6
    if used > 0.99 * CAPACITY and first_full is None:
        first_full = (step, at)
    s["cache_GiB_end"] = round(used / (1 << 30), 2)
    s["cache_items_end"] = len(cache)

print("cache first reached 99% of 4 GiB at step", first_full)
for step in sorted(per):
    print(step, json.dumps({k: (round(v) if isinstance(v, float) else v) for k, v in per[step].items()}))
print("failed requests (no output recorded):", failed)
