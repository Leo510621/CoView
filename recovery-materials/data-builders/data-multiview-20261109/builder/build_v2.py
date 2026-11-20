"""Construct the frozen two-split v2 manifests from v1 plus reviewed native-image pools."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import itertools
import json
from pathlib import Path
import random
import re
import sys
import tempfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1] / "data-rebuild-20261109"
sys.dont_write_bytecode = True
sys.path.insert(0, str(V1))
from geometry import best_remote, boxes, local_tiles, shapes

CORPUS = "/home/news1/learning to colloborate/bench/AirCopBench/"
SUPPLEMENT = "/home/news1/learning to colloborate/bench/CoViewSupplements/"
LABELS = "ABCD"
STRATA = ("local", "single", "multi")
SEED = 20261109


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def stratum(row):
    if not row["annotations"]["needs_collaboration"]:
        return "local"
    n = len(row["collaborators"])
    if n == 0:
        raise ValueError("collaboration requires a candidate")
    return "single" if n == 1 else "multi"


def input_key(row):
    return (row["local_image"], tuple(sorted(c["image"] for c in row["collaborators"])),
            row["question"].strip().casefold(), tuple(sorted(row["options"].values())))


def add_old():
    parts = {"train": [], "val": []}
    for original in ("train", "val", "test"):
        evidence = {e["episode_id"]: e for e in read(V1 / "release" / f"{original}-evidence.jsonl")}
        rows = read(V1 / "release" / f"{original}.jsonl")
        if len(rows) != len(evidence):
            raise ValueError(f"v1 evidence mismatch in {original}")
        for row in rows:
            key = evidence[row["episode_id"]]
            key["v2_origin"] = {"kind": "retained_v1", "split": original, "episode_id": row["episode_id"]}
            key["_old_options"] = row["options"].copy()
            row["split"] = "train" if original == "train" else "val"
            parts[row["split"]].append((row, key))
    return parts


def proposed(row, source, index, images):
    local = row["local_image"]
    candidates = row["collaborators"]
    paths = [local, *(v["image"] for v in candidates)]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate image within the episode")
    if len({v["id"] for v in candidates}) != len(candidates) or row["local_view_id"] in {v["id"] for v in candidates}:
        raise ValueError("duplicate camera identity")
    meta = [images[p] for p in paths]
    splits = {"val" if m["partition"] in ("val", "test") else m["partition"] for m in meta}
    if len(splits) != 1 or not splits <= {"train", "val"}:
        raise ValueError("quarantined image or split mismatch")
    split = splits.pop()
    if len({m["scene"] for m in meta}) != 1 or (len({m["capture"] for m in meta}) != 1 and not row.get("pair_id")):
        raise ValueError("incompatible scenes/captures")
    choices = row["choices"]
    if len(set(choices)) != 4 or len(choices) != 4 or row["gold_text"] not in choices:
        raise ValueError("invalid options/gold")
    need = row["needs_collaboration"]
    if type(need) is not bool or row["difficulty"] not in (1, 2, 3):
        raise ValueError("invalid supervision/difficulty")
    if not row["question"].strip():
        raise ValueError("empty question")
    descriptions = [row["local_view_description"], *(v["description"] for v in candidates)]
    if any(not d.strip() or len(d.split()) > 40 for d in descriptions) or len({d.strip(" .").casefold() for d in descriptions}) != len(paths):
        raise ValueError("duplicate, missing or long camera descriptions")
    partner = row.get("correct_partner")
    ev = deepcopy(row["evidence"])
    if need:
        matches = [c for c in candidates if c["id"] == partner]
        if len(matches) != 1 or matches[0]["image"] != ev["target_image"]:
            raise ValueError("target photo and gold camera disagree")
        bb = boxes(ev.get("target_bbox_xyxy") or ev.get("roi_xyxy_normalized") or ev.get("examined_region_xyxy"))
        if not bb and ev.get("remote_crop_grid_xyxy") and "count" in ev["task"]:
            bb = boxes([v / 16 for v in ev["remote_crop_grid_xyxy"]])
            ev["examined_region_xyxy"] = list(bb[0])
        remote = best_remote(bb, ev.get("remote_crop_grid_xyxy")) if bb else None
        if not remote:
            raise ValueError("missing admissible remote target evidence")
        ev["verified_remote_rect"] = remote
    elif partner not in (None, "NONE") or ev.get("target_image", local) != local:
        raise ValueError("local answer has a different evidence source")
    local_boxes = boxes(ev.get("local_support_boxes"))
    if not need and not local_boxes:
        local_boxes = boxes(ev.get("target_bbox_xyxy") or ev.get("roi_xyxy_normalized"))
    tiles = local_tiles(local_boxes) if local_boxes else ev.get("verified_local_tiles") or ev.get("local_tiles")
    if local_boxes and not tiles:
        raise ValueError("local evidence cannot be covered")
    if tiles:
        numbers = [int(t[1:])-1 for t in tiles if re.fullmatch(r"T(?:0[1-9]|1[0-6])", t)]
        if len(numbers) != len(tiles) or len(set(numbers)) != len(numbers) or tuple(sorted(numbers)) not in {g for _, g in shapes()}:
            raise ValueError("illegal or non-replaceable local tile shape")
        ev["verified_local_tiles"] = tiles
    elif not need:
        raise ValueError("missing local evidence")
    if not isinstance(row["source_episode_ids"], list):
        raise ValueError("source_episode_ids must be an array")
    slug = re.sub(r"[^a-z0-9]+", "-", (source.parent.name + "-" + source.stem).lower()).strip("-")
    eid = f"coview-multiview-v2-{split}-{slug}-{index+1:04d}"
    def image_path(photo):
        return images[photo].get("_runtime_root", CORPUS) + photo

    manifest = {
        "episode_id": eid, "question": row["question"], "local_image": image_path(local),
        "collaborators": [{**{k: v[k] for k in ("id", "description")}, "image": image_path(v["image"])} for v in candidates],
        "options": dict(zip(LABELS, choices)), "answer": LABELS[choices.index(row["gold_text"])],
        "split": split, "source_group": meta[0]["capture"],
        "annotations": {"local_view_id": row["local_view_id"], "needs_collaboration": need,
                        "official_partner": partner if need else None, "local_view_description": descriptions[0], "difficulty": row["difficulty"]},
    }
    public_group = row.get("option_mapping_group") or row.get("pair_id") or ev.get("control_of_pair")
    provenance = {"episode_id": eid, "pair_id": row.get("pair_id"), "pair_member": row.get("pair_member"),
                  "option_mapping_group": public_group, "diagnostic_group": row.get("diagnostic_group") or row.get("matched_group_id"),
                  "pool": (source.relative_to(HERE.parent) if source.is_relative_to(HERE.parent) else source).as_posix(),
                  "pool_row": index, "scene": meta[0]["scene"], "capture": meta[0]["capture"],
                  "source_episode_ids": row["source_episode_ids"], "task": ev["task"], "gold_text": row["gold_text"],
                  "evidence": ev, "needs_collaboration": need, "difficulty": row["difficulty"],
                  "v2_origin": {"kind": "addition", "image_partitions": [m["partition"] for m in meta]}}
    group_fields = ("matched_group_id", "matched_member", "diagnostic_member", "diagnostic_protocol",
                    "origin_capture", "source_category", "source_url", "review_sheet", "source_license")
    provenance.update({field: row[field] for field in group_fields if field in row})
    return manifest, provenance


def balance(records):
    """MILP picks one option ordering per registered group; minimizes reordered legacy rows."""
    groups = defaultdict(list)
    counts = Counter()
    for row, key in records:
        group = key.get("option_mapping_group") or key.get("diagnostic_group") or row["episode_id"]
        groups[(group, row["question"], tuple(sorted(row["options"].values())))].append((row, key))
        counts[stratum(row)] += 1
    off = {s: n for s, n in counts.items() if n % 4}
    if off:
        raise ValueError(f"add real cases before exact within-stratum balance: {off}")
    units = list(groups.values())
    rng = random.Random(SEED)
    rng.shuffle(units)
    # Within the multi-camera stratum preserve balanced option frequencies for each menu size as well.
    by_size = Counter(len(r["collaborators"]) for r, _ in records if stratum(r)=="multi")
    sizes = sorted(by_size)
    slots = [*STRATA, *sizes]
    lower = [counts[s]//4 for s in STRATA for _ in LABELS] + [by_size[n]//4 for n in sizes for _ in LABELS]
    upper = [counts[s]//4 for s in STRATA for _ in LABELS] + [(by_size[n]+3)//4 for n in sizes for _ in LABELS]
    rows, cols, data, options, cost = [], [], [], [], []
    for i, group in enumerate(units):
        possible = list(itertools.permutations(group[0][0]["options"].values()))
        rng.shuffle(possible)
        best = {}
        for order in possible:
            effects = Counter()
            for row, e in group:
                letter = order.index(e["gold_text"])
                kind = stratum(row)
                effects[slots.index(kind)*4+letter] += 1
                if kind=="multi":
                    effects[slots.index(len(row["collaborators"]))*4+letter] += 1
            effect_key = tuple(sorted(effects.items()))
            edits = sum("_old_options" in e and tuple(e["_old_options"].values()) != order for _, e in group)
            if effect_key not in best or best[effect_key][0] > edits:
                best[effect_key] = (edits, order)
        for effect, (edits, order) in best.items():
            col = len(options)
            options.append((i, order))
            cost.append(edits)
            rows.append(i); cols.append(col); data.append(1)
            for cell, n in effect:
                rows.append(len(units)+cell); cols.append(col); data.append(n)
    lb = np.asarray([1]*len(units) + lower)
    ub = np.asarray([1]*len(units) + upper)
    mat = coo_matrix((data, (rows, cols)), shape=(len(lb), len(cost))).tocsr()
    result = milp(np.asarray(cost, dtype=float), integrality=np.ones(len(cost)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(mat, lb, ub), options={"mip_rel_gap": 0})
    if not result.success or result.x is None:
        raise ValueError(f"cannot satisfy frozen groups and quotas: {result.message}")
    chosen = np.rint(result.x).astype(int)
    check_totals = mat @ chosen
    if np.any(check_totals < lb) or np.any(check_totals > ub):
        raise ValueError("invalid solver assignment")
    for k, use in enumerate(chosen):
        if use:
            i, order = options[k]
            for row, key in units[i]:
                row["options"] = dict(zip(LABELS, order))
                row["answer"] = LABELS[order.index(key["gold_text"])]
    return int(round(result.fun))


def order_candidates(records):
    """Counterbalance new independent menus by pool and candidate count. Keep registered controls fixed."""
    rng = random.Random(SEED + 2)
    positions = defaultdict(Counter)
    fixed_slots = defaultdict(Counter)
    movable = defaultdict(list)
    for row, key in records:
        menu = row["collaborators"]
        if not row["annotations"]["needs_collaboration"] or len(menu) < 2:
            continue
        slot = next(i for i,v in enumerate(menu) if v["id"]==row["annotations"]["official_partner"])
        bucket = (key["pool"], len(menu))
        if "_old_options" in key or key.get("option_mapping_group") or key.get("diagnostic_group"):
            positions[len(menu)][slot] += 1
            fixed_slots[bucket][slot] += 1
        else:
            movable[bucket].append(row)
    for bucket in sorted(movable):
        bucket_count = fixed_slots[bucket]
        items = movable[bucket]
        rng.shuffle(items)
        k = bucket[1]
        for row in items:
            slots = list(range(k))
            rng.shuffle(slots)
            slot = min(slots, key=lambda i: (bucket_count[i], positions[k][i]))
            menu = row["collaborators"]
            desired = next(v for v in menu if v["id"]==row["annotations"]["official_partner"])
            foils = [v for v in menu if v is not desired]
            rng.shuffle(foils)
            foils.insert(slot, desired)
            row["collaborators"] = foils
            bucket_count[slot] += 1
            positions[k][slot] += 1


def curriculum(items):
    """Start each level with local and single-camera requests; rotate scenes within each task."""
    rng = random.Random(SEED)
    sequence = []
    for level in (1, 2, 3):
        queues = {t: defaultdict(list) for t in STRATA}
        for row, key in items:
            if key["difficulty"] == level:
                queues[stratum(row)][key["scene"]].append((row, key))
        ordered = {}
        for kind, scenes in queues.items():
            for scene in scenes:
                rng.shuffle(scenes[scene])
            ordered[kind] = []
            while any(scenes.values()):
                active = [s for s, v in scenes.items() if v]
                rng.shuffle(active)
                ordered[kind].extend(scenes[s].pop() for s in active)
        # Approximate level proportions while ensuring an early encounter with each available task type.
        total = {s: len(q) for s, q in ordered.items()}
        cursor = Counter()
        while any(cursor[s] < total[s] for s in STRATA):
            s = min((s for s in STRATA if cursor[s] < total[s]), key=lambda s: cursor[s]/total[s])
            sequence.append(ordered[s][cursor[s]])
            cursor[s] += 1
    return sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--extra-index", type=Path, action="append", default=[], help="additional source image assignments (same format as v1 switchboard)")
    parser.add_argument("--inventory", action="store_true", help="show strata and required modulo-4 additions without building")
    parser.add_argument("--omit", action="append", default=[], help="explicit NEW episode ID (balance surplus); omissions are recorded")
    args = parser.parse_args()
    if not args.inventory and (args.out is None or args.out.exists()):
        parser.error("--out must designate a new directory")
    images = {m["image"]: m for m in read(V1 / "split/image_assignments.jsonl")}
    supplementary = []
    for src in args.extra_index:
        for item in read(src):
            name = item["image"]
            if name in images or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"duplicate or invalid supplemental image {name}")
            if not item["scene"] or not item["capture"] or item["partition"] not in ("train", "val", "test"):
                raise ValueError(f"missing source assignment for {name}")
            images[name] = {**item, "_runtime_root": SUPPLEMENT}
            supplementary.append(item)
    data = add_old()
    seen = {input_key(r) for rows in data.values() for r, _ in rows}
    ids = {r["episode_id"] for records in data.values() for r, _ in records}
    omitted = []
    view_rng = random.Random(SEED + 1)
    for path in args.pool:
        for i, raw in enumerate(read(path)):
            try:
                row, key = proposed(raw, path.resolve(), i, images)
            except Exception as err:
                raise ValueError(f"{path} row {i+1}: {err}") from err
            if key.get("option_mapping_group") or key.get("diagnostic_group"):
                row["collaborators"].sort(key=lambda c: c["id"])
            else:
                view_rng.shuffle(row["collaborators"])
            uid = row["episode_id"]
            if uid in ids or input_key(row) in seen:
                raise ValueError(f"duplicate ID or public inputs at {path} row {i+1}")
            ids.add(uid); seen.add(input_key(row))
            if uid in args.omit:
                omitted.append({"episode_id": uid, "pool": key["pool"], "pool_row": i, "reason": "new-pool balancing surplus"})
                continue
            data[row["split"]].append((row, key))
    if set(args.omit) != {r["episode_id"] for r in omitted}:
        raise ValueError("--omit supports new proposals only; a requested ID was absent")
    counts = {s: Counter(stratum(r) for r, _ in records) for s, records in data.items()}
    if args.inventory:
        print(json.dumps({s: {t: [n[t], -n[t] % 4] for t in STRATA} for s, n in counts.items()}, indent=2))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".assembling-v2-") as temp:
        out = Path(temp)/"release"
        out.mkdir()
        edits = {}
        for split, records in data.items():
            order_candidates(records)
            edits[split] = balance(records)
            if split == "train":
                records = curriculum(records)
            for r, k in records:
                old = k.pop("_old_options", None)
                if old and old != r["options"]:
                    k["v2_origin"]["previous_options"] = old
                    k["v2_origin"]["previous_answer"] = next(c for c, v in old.items() if v == k["gold_text"])
            write_rows(out/f"{split}.jsonl", [r for r, _ in records])
            write_rows(out/f"{split}-evidence.jsonl", [k for _, k in records])
            if split == "train":
                schedule = [r["episode_id"] for r, _ in records]
                dump(out/"train-schedule.json", schedule)
                write_rows(out/"curriculum.jsonl", [{"position": i+1, "episode_id": r["episode_id"], "difficulty": k["difficulty"], "route": stratum(r)} for i, (r, k) in enumerate(records)])
        write_rows(out/"extra-image-assignments.jsonl", supplementary)
        write_rows(out/"omitted-additions.jsonl", omitted)
        from verify_v2 import verify
        report = verify(out, V1)
        report["minimum_legacy_option_reorders"] = edits
        dump(out/"verification.json", report)
        from route_diagnostics import report_for
        dump(out/"partner-selection-diagnostics.json", report_for(out))
        out.rename(args.out)
    print(json.dumps({s: report["splits"][s]["strata"] for s in data}, ensure_ascii=False))


if __name__ == "__main__":
    main()
