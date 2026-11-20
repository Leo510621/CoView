"""Independently reread the exported two-split manifests and the immutable v1 sources."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import argparse
import json
import re

LETTERS = "ABCD"
CORPUS = "/home/news1/learning to colloborate/bench/AirCopBench/"
SUPPLEMENT = "/home/news1/learning to colloborate/bench/CoViewSupplements/"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def verify_tiles(tiles):
    cells = {((int(t[1:])-1) % 4, (int(t[1:])-1) // 4) for t in tiles}
    check(all(re.fullmatch("T(0[1-9]|1[0-6])", t) for t in tiles)
          and 0 < len(tiles) == len(cells) <= 8, f"invalid tiles {tiles}")
    reached = {next(iter(cells))}
    while True:
        step = reached | {p for p in cells if any(abs(p[0]-x)+abs(p[1]-y) == 1 for x,y in reached)}
        if step == reached:
            break
        reached = step
    check(reached == cells, f"disconnected tiles {tiles}")
    check(any(all(0 <= x+dx < 4 and 0 <= y+dy < 4 and (x+dx, y+dy) not in cells for x,y in cells)
              for dx,dy in product(range(-3,4), repeat=2)), f"no same-shape donor {tiles}")


def verify(folder, old):
    source_episodes = {m["id"]:m for m in read(old/"split/original_episode_assignments.jsonl")}
    original = {}
    old_keys = {}
    for sp in ("train", "val", "test"):
        rows = read(old/"release"/f"{sp}.jsonl")
        original.update({r["episode_id"]: (sp,r) for r in rows})
        old_keys.update({k["episode_id"]: k for k in read(old/"release"/f"{sp}-evidence.jsonl")})
    images = {i["image"]: i for i in read(old/"split/image_assignments.jsonl")}
    absolute = {CORPUS+p: data for p,data in images.items()}
    for extra in read(folder/"extra-image-assignments.jsonl"):
        check(extra["image"] not in images, "supplemental image reuses native key")
        images[extra["image"]] = extra
        absolute[SUPPLEMENT + extra["image"]] = extra
    check(not (folder/"test.jsonl").exists(), "output has unexpected TEST manifest")
    report = {"splits": {}, "cross_split_overlap": {}, "legacy_counts": {}, "original_train1200": {}}
    all_ids, mapped_old = set(), Counter()
    resources = {}
    input_union = set()
    current_groups = {}
    for sp in ("train", "val"):
        rows = read(folder/f"{sp}.jsonl")
        ev = read(folder/f"{sp}-evidence.jsonl")
        keys = {r["episode_id"]:r for r in ev}
        ids = [r["episode_id"] for r in rows]
        check(len(ids)==len(set(ids))==len(keys)==len(ev) and set(ids)==keys.keys(), "missing or duplicate evidence")
        check(all_ids.isdisjoint(ids), "shared episode ID")
        all_ids.update(ids)
        labels = {s:Counter() for s in ("local","single","multi")}
        answer_by_menu = defaultdict(Counter)
        new = Counter(); wordings = defaultdict(set); percent = Counter(); bands = Counter()
        slot = Counter(); upstream = set(); routeposition = Counter()
        source_counts = defaultdict(Counter)
        route_scenes = defaultdict(set); route_captures = defaultdict(set)
        material = {s:set() for s in ("image_paths","recording_scenes","captures")}
        pairs = defaultdict(list); holdlayout = defaultdict(list); diagnostics = defaultdict(list)
        for row in rows:
            rid = row["episode_id"]; key = keys[rid]; ann = row["annotations"]
            check(row["split"]==sp and key["episode_id"]==rid and key["difficulty"]==ann["difficulty"], rid)
            if rid in original:
                osp, pre = original[rid]
                check(sp==("train" if osp=="train" else "val"), rid)
                check({k:v for k,v in pre.items() if k not in ("split", "options","answer")} ==
                      {k:v for k,v in row.items() if k not in ("split","options","answer")}, f"{rid}: legacy row changed")
                check(set(pre["options"].values()) == set(row["options"].values()), f"{rid}: changed alternatives")
                check(all(key[k]==v for k,v in old_keys[rid].items()), f"{rid}: legacy evidence changed")
                check(key["v2_origin"]["kind"]=="retained_v1" and key["v2_origin"]["split"]==osp, rid)
                mapped_old[osp]+=1
                if pre["options"] != row["options"]:
                    check(pre["options"]==key["v2_origin"]["previous_options"] and pre["answer"]==key["v2_origin"]["previous_answer"], rid)
            else:
                check(key["v2_origin"]["kind"]=="addition", f"{rid}: missing origin")
            need = ann["needs_collaboration"]; candidates = row["collaborators"]
            check(type(need) is bool and need==key["needs_collaboration"], rid)
            descriptions = [ann["local_view_description"], *(v["description"] for v in candidates)]
            check(all(d.strip() and len(d.split())<=40 for d in descriptions)
                  and len(set(d.strip(" .").casefold() for d in descriptions))==len(descriptions), f"{rid}: descriptions")
            check(len(set(v["id"] for v in candidates))==len(candidates) and ann["local_view_id"] not in {v["id"] for v in candidates}, f"{rid}: camera IDs")
            category = "local" if not need else ("single" if len(candidates)==1 else "multi")
            check(not need or candidates, rid)
            check(list(row["options"])==list(LETTERS) and len(set(row["options"].values()))==4, rid)
            check(row["options"].get(row["answer"])==key["gold_text"], rid)
            labels[category][row["answer"]]+=1
            if need:
                answer_by_menu[len(candidates)][row["answer"]] += 1
            if rid not in original:
                new[category] += 1
            wordings[category].add(row["question"])
            source_counts[category][key["scene"].split("/")[0]] += 1
            route_scenes[category].add(key["scene"])
            route_captures[category].add(key["capture"])
            percent[category]+=int(bool(re.search(r"\d(?:\.\d+)?%", row["question"])))
            bands[category]+=int(bool(re.search(r"\b(?:half|band|quarter)\b", row["question"], re.I)))
            paths = [row["local_image"], *(c["image"] for c in candidates)]
            sig = (paths[0], tuple(sorted(paths[1:])), row["question"].strip().casefold(), tuple(sorted(row["options"].values())))
            check(sig not in input_union, f"{rid}: duplicate inputs"); input_union.add(sig)
            check(len(set(paths))==len(paths) and all(p in absolute for p in paths), rid)
            cases = [absolute[p] for p in paths]
            check(all(i["partition"] in (("train",) if sp=="train" else ("val","test")) for i in cases), rid)
            check(all(i["scene"]==key["scene"] for i in cases) and cases[0]["capture"]==key["capture"]==row["source_group"], rid)
            check(key.get("pair_id") or len({i["capture"] for i in cases})==1, rid)
            for c in cases:
                material["image_paths"].add(c["image"]);material["recording_scenes"].add(c["scene"]);material["captures"].add(c["capture"])
            for source_id in key["source_episode_ids"]:
                check(source_id in source_episodes, f"{rid}: unknown upstream episode {source_id}")
                check(source_episodes[source_id]["capture"] in {c["capture"] for c in cases},
                      f"{rid}: cited upstream frame is absent")
            upstream.update(key["source_episode_ids"])
            proof = key["evidence"]
            if need:
                ids_remote = [c["id"] for c in candidates]
                check(ann["official_partner"] in ids_remote, rid)
                partner = candidates[ids_remote.index(ann["official_partner"])]
                check(proof["target_image"]==absolute[partner["image"]]["image"], rid)
                if len(candidates)>1:
                    slot[str(ids_remote.index(ann["official_partner"])+1)] += 1
                    routeposition[partner["id"]] += 1
                x,y,X,Y=proof["verified_remote_rect"]; w,h=X-x,Y-y
                check((w,h) in ((8,4),(8,8),(12,8),(16,8)) and 0<=x<X<=16 and 0<=y<Y<=16 and (max(x,16-X)>=w or max(y,16-Y)>=h), f"{rid}: remote rectangle")
                targets=proof.get("target_bbox_xyxy") or proof.get("roi_xyxy_normalized") or proof.get("examined_region_xyxy")
                check(targets, f"{rid}: missing ground truth region")
                for a,b,A,B in ([targets] if isinstance(targets[0],(float,int)) else targets):
                    check(x/16-1e-6<=a<A<=X/16+1e-6 and y/16-1e-6<=b<B<=Y/16+1e-6, f"{rid}: remote crop misses target")
            else:
                check(ann["official_partner"] is None, rid)
            tiles = proof.get("verified_local_tiles") or proof.get("local_tiles")
            if tiles:
                verify_tiles(tiles)
            else:
                check(need, f"{rid}: missing local evidence")
            if key.get("option_mapping_group") or key.get("diagnostic_group"):
                group = key.get("option_mapping_group") or key["diagnostic_group"]
                holdlayout[group,row["question"],tuple(sorted(row["options"].values()))].append(tuple(row["options"].values()))
            if key.get("pair_id"):
                pairs[key["pair_id"]].append(row)
            for group in {key.get("option_mapping_group"), key.get("diagnostic_group")} - {None}:
                diagnostics[group].append(row)
        check(all(len(set(v))==1 for v in holdlayout.values()), f"{sp}: registered layouts changed")
        for name, members in pairs.items():
            check(len(members)==2, name)
            a,b = members
            check(a["local_image"]==b["local_image"] and a["question"]==b["question"] and a["options"]==b["options"] and a["answer"]!=b["answer"], name)
            check([(c["id"],c["description"]) for c in a["collaborators"]]==[(c["id"],c["description"]) for c in b["collaborators"]], name)
        for name, members in diagnostics.items():
            current_groups[sp,name] = [r["episode_id"] for r in members]
        for key in labels:
            check(len({labels[key][c] for c in LETTERS})==1, f"{sp}/{key}: unequal answer counts {labels[key]}")
        for menu_size, counts in answer_by_menu.items():
            sizes = [counts[c] for c in LETTERS]
            check(max(sizes)-min(sizes) <= 1, f"{sp}/needs/{menu_size}: imbalanced answer positions")
        if sp == "train":
            seq = json.loads((folder/"train-schedule.json").read_text())
            curr = read(folder/"curriculum.jsonl")
            check(ids==seq==[r["episode_id"] for r in curr], "schedule mismatch")
            check([r["position"] for r in curr]==list(range(1,len(curr)+1)), "invalid schedule positions")
            diff = [r["annotations"]["difficulty"] for r in rows]
            check([r["difficulty"] for r in curr]==diff==sorted(diff), "difficulty out of order")
            source_rows=read(old/"split/original_episode_assignments.jsonl")
            original1200={i["id"] for i in source_rows if i["upstream_split"]=="train"}
            report["original_train1200"]={"source_ids":len(original1200),"linked_original_ids":len(original1200 & upstream),
                                         "unlinked_original_ids":len(original1200-upstream)}
        if sp == "val":
            prior = {}
            for name in ("original_episode_assignments", "expR_episode_assignments"):
                previous = [m for m in read(old/"split"/f"{name}.jsonl") if m["upstream_split"]=="train"]
                previous_scenes = {m["scene"] for m in previous}
                previous_captures = {m["capture"] for m in previous}
                prior[name] = {
                    "unit": "held-out rows from scene/capture listed in prior TRAIN manifest; optimizer exposure unknown",
                    "share_prior_scene": sum(k["scene"] in previous_scenes for k in ev),
                    "share_prior_capture": sum(k["capture"] in previous_captures for k in ev),
                    "heldout_rows": len(ev),
                }
            report["historical_training_manifest_overlap"] = prior
        material["upstream_episode_ids"] = upstream
        resources[sp]=material
        report["splits"][sp]={"rows":len(rows),"strata":{s:{"cases":sum(labels[s].values()),"answers":{c:labels[s][c] for c in LETTERS},"added":new[s],
                              "distinct_wordings":len(wordings[s]),"recording_scenes":len(route_scenes[s]),"captures":len(route_captures[s]),
                              "by_source":dict(source_counts[s]),"percentage_question":percent[s],"half_band_quarter_question":bands[s]} for s in labels},
                            "answers_by_needed_partner_menu_size":{n:{c:cs[c] for c in LETTERS} for n,cs in answer_by_menu.items()},
                            "gold_partner_slot_multiple_only":dict(slot),"gold_partner_identity_multiple_only":dict(routeposition),
                            "resources":{k:len(v) for k,v in material.items()},"matched_pairs":len(pairs)}
    check(set(original)<=all_ids and sum(mapped_old.values())==len(original), "legacy row omitted")
    report["legacy_counts"]=dict(mapped_old)
    for field in resources["train"]:
        overlap=resources["train"][field]&resources["val"][field]
        report["cross_split_overlap"][field]=len(overlap)
        check(not overlap, f"train/val {field}: {sorted(overlap)}")
    old_registered=json.loads((old/"release/matched-groups.json").read_text())
    for osp,groups in old_registered.items():
        for g in groups:
            groupids=set(current_groups.get(("train" if osp=="train" else "val",g["group"]),[]))
            check(set(g["episode_ids"])<=groupids, f"missing registered diagnostic group {g['group']}")
    report["registered_v1_diagnostic_groups"]={s:len(g) for s,g in old_registered.items()}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("release",type=Path);args=p.parse_args()
    old=Path(__file__).resolve().parents[2]/"data-rebuild-20261109"
    print(json.dumps(verify(args.release,old),indent=2))
