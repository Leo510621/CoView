"""Run a deterministic text-only router over public questions and partner descriptions."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import re


STOP = set("""a an the is are was were does do did can on at in from to of by into out with for and as or around
beside next near along above below over under this that these those which what how where whose how many color
colours colored coloured picture pictures image images local remote view views looks look looking shows faces
looking facing frame scene camera cameras uav field point each object objects target original identify choose select
visible directly use current other across answer observe inspect depicted given only its their it them one both two
first second if otherwise evidence location spot between its has have question option directly relative scene""".split())


def words(text):
    tokens = re.findall(r"[a-z]+", text.lower())
    return {t[:-1] if len(t)>4 and t.endswith("s") and not t.endswith("ss") else t for t in tokens if t not in STOP}


def run(folder, split):
    read = lambda f: [json.loads(l) for l in f.read_text().splitlines()]
    rows = read(folder/f"{split}.jsonl")
    keys = {e["episode_id"]: e for e in read(folder/f"{split}-evidence.jsonl")}
    groups = defaultdict(list)
    for row in rows:
        ann = row["annotations"]
        candidates = row["collaborators"]
        if not ann["needs_collaboration"] or len(candidates)<2:
            continue
        key = keys[row["episode_id"]]
        menu = [c["id"] for c in candidates]
        partner = ann["official_partner"]
        q = words(row["question"])
        scores = [len(q & words(c["description"])) for c in candidates]
        best = {i for i,s in enumerate(scores) if s==max(scores)}
        gold = menu.index(partner)
        public_support = {
            "id": row["episode_id"], "gold_slot": gold+1, "gold_partner": partner, "menu": menu, "candidate_count": len(menu),
            "gold_score": scores[gold], "best_score": max(scores), "unique": len(best)==1,
            "gold_in_top": gold in best, "text_tie_credit": int(gold in best)/len(best),
            "chance_credit": 1/len(menu), "maximum_tie": len(best),
            "gold_overlap": sorted(q & words(candidates[gold]["description"])),
        }
        origin = key.get("v2_origin", {}).get("kind","retained_v1")
        for name in ("all", origin, (origin+"|"+key["pool"]), f"{len(menu)} candidates"):
            groups[name].append(public_support)
    result = {}
    for group, rows in groups.items():
        n = len(rows)
        priors = Counter(r["gold_partner"] for r in rows)
        named = sorted({c for r in rows for c in r["menu"]}, key=lambda c: (-priors[c], c))
        id_only = sum(next(c for c in named if c in r["menu"]) == r["gold_partner"] for r in rows)
        result[group] = {
            "rows": n, "gold_partner_slot": dict(Counter(r["gold_slot"] for r in rows)),
            "gold_uav": dict(priors), "uav_offered": dict(Counter(c for r in rows for c in r["menu"])),
            "in_sample_id_frequency_router": {"order": named, "correct": id_only, "rows": n},
            "distinct_question_row_ids": len({r["id"] for r in rows}),
            "unique_correct_text_winner": sum(r["unique"] and r["gold_in_top"] for r in rows),
            "unique_wrong_text_winner": sum(r["unique"] and not r["gold_in_top"] for r in rows),
            "tied_text_scores": sum(not r["unique"] for r in rows),
            "no_word_in_common_with_any_view": sum(r["best_score"]==0 for r in rows),
            "expected_text_choice_accuracy_with_uniform_ties": sum(r["text_tie_credit"] for r in rows)/n,
            "uniform_random_accuracy": sum(r["chance_credit"] for r in rows)/n,
        }
    return result,groups["all"]


def answer_text_check(folder, split):
    """Flag literal option phrases in public camera descriptions for subsequent image-based review."""
    read = lambda f: [json.loads(l) for l in f.read_text().splitlines()]
    rows = read(folder/f"{split}.jsonl")
    keys = {e["episode_id"]: e for e in read(folder/f"{split}-evidence.jsonl")}
    totals = defaultdict(Counter)
    flags = []
    for row in rows:
        ann = row["annotations"]
        descriptions = [(ann["local_view_id"],ann["local_view_description"])] + [(c["id"],c["description"]) for c in row["collaborators"]]
        phrases = {c: re.findall(r"[a-z]+|[0-9]+",text.casefold()) for c,text in row["options"].items()}
        exact = {c:[] for c in phrases}
        for view, text in descriptions:
            words = re.findall(r"[a-z]+|[0-9]+", text.casefold())
            for label, phrase in phrases.items():
                if phrase and any(words[i:i+len(phrase)]==phrase for i in range(len(words))):
                    exact[label].append(view)
        selected = [c for c in phrases if exact[c]]
        e = keys[row["episode_id"]]
        origin = e.get("v2_origin",{}).get("kind","retained_v1")
        for subset in ("all", origin, origin+"|"+e["pool"]):
            out = totals[subset]
            out["rows"]+=1
            out["gold_literal_in_description"]+=bool(exact[row["answer"]])
            out["unique_literal_choice_correct"]+=len(selected)==1 and selected[0]==row["answer"]
            out["unique_literal_choice_incorrect"]+=len(selected)==1 and selected[0]!=row["answer"]
            out["no_literal_choice"]+=not selected
        if exact[row["answer"]]:
            flags.append({"id":row["episode_id"],"pool":e["pool"],"option":row["options"][row["answer"]],
                          "gold_literal_camera_ids":exact[row["answer"]],"other_options_present":len(selected)-1})
    return {"summary":totals,"gold_literal_flags_for_review":flags}


def report_for(release):
    report = {"rule":"Count distinct content words shared by the question and each public description, with stop-word removal and simple plural normalization. Score ties by their uniform expected credit. Measures partner-selection shortcut only, not answer correctness.",
              "identity_prior":"The ID frequency order is fitted and evaluated within the listed subset. This is a descriptive in-sample statistic, not a held-out model estimate.",
              "literal_answer_check_rule": "Search public local/candidate camera descriptions for each full option as an exact token sequence. Flags need visual and semantic review; absence does not rule out indirect leakage.",
              "splits":{}, "answer_literal_check":{}}
    for split in ("train","val"):
        report["splits"][split],_=run(release,split)
        report["answer_literal_check"][split]=answer_text_check(release,split)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("release",type=Path);p.add_argument("--output",type=Path)
    args=p.parse_args()
    text=json.dumps(report_for(args.release),indent=2,ensure_ascii=False)
    if args.output:
        args.output.write_text(text+"\n")
    else:
        print(text)
