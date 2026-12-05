"""Rebuild v3.6 input tables from raw official candidate/CSV records."""
import argparse
import bisect
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime

csv.field_size_limit(10**9)
KS = [1, 2, 3, 5, 10, 20, 50]
SPLITS = ["train", "valid", "test_web", "test_iid", "test_geo", "test_cat", "test_vis"]
ACT = re.compile(r'^([A-Za-z_]+)\(')
UID = re.compile(r'uid\s*=\s*"([0-9a-f\-]{8,})"')
VP = re.compile(r'Viewport\(height=(\d+), width=(\d+)\)')
URL = re.compile(r'url="https?://([^/\"]+)')
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
BBOX = re.compile(rf"x=({NUMBER}) y=({NUMBER}) width=({NUMBER}) height=({NUMBER})(?![\d.eE])")
ELEMENT = {"click", "text_input", "submit", "change"}


def website(netloc):
    parts = netloc.split(":")[0].lower().split(".")
    if parts[0] == "www" and len(parts) > 2:
        parts = parts[1:]
    second = {"co", "com", "org", "net", "gov", "edu", "ac"}
    if len(parts) >= 3 and parts[-2] in second:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else netloc


def official_csv(path):
    targets, sites = {}, {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            demo = row["demo"].split("_")[-1]
            blob = (row.get("action_history") or "") + " " + (row.get("utterances") or "")
            match = URL.search(blob)
            if demo not in sites and match:
                sites[demo] = website(match.group(1))
            action = (row.get("action") or "").strip()
            a, u = ACT.match(action), UID.search(action)
            if a and u and a.group(1) in ELEMENT:
                key = (demo, int(row["turn"]))
                if key in targets:
                    raise ValueError(f"Duplicate official key {key}")
                targets[key] = {"uid": u.group(1), "intent": a.group(1)}
    return targets, sites


def bbox_visible(text, w, h):
    match = BBOX.search(text or "")
    if match is None:
        return False, "unparsed"
    x, y, bw, bh = map(float, match.groups())
    if not all(map(math.isfinite, (x, y, bw, bh))) or bw < 0 or bh < 0:
        raise ValueError("Invalid bbox geometry")
    return x < w and y < h and x + bw > 0 and y + bh > 0, "parsed"


def write_table(path, columns, rows):
    if path.exists():
        raise FileExistsError(path)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def build(raw, out, split):
    candidates = raw / "candidates" / f"{split}.jsonl"
    source_csv = raw / "csv" / f"data_{split}.csv"
    before = {str(path): runtime.sha256(path) for path in (candidates, source_csv)}
    targets, sites = official_csv(source_csv)
    groups, stats = {}, Counter()
    target_uids = {}
    for (demo, _), target in targets.items():
        target_uids.setdefault(demo, set()).add(target["uid"])
    traced = {demo: set() for demo in target_uids}
    with candidates.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["demo_name"].split("_")[-1], int(row["turn_index"]))
            rank, label = int(row["rank"]), int(row["label"])
            score = float(row["score"])
            uid = row["uid"]
            if uid in target_uids.get(key[0], ()):
                traced[key[0]].add(uid)
            if rank < 1 or label not in (0, 1) or not math.isfinite(score):
                raise ValueError(f"Invalid candidate {split}:{line_no}")
            stats["negative_retrieval_score_records"] += int(score < 0)
            if key in targets and label != int(uid == targets[key]["uid"]):
                raise ValueError(f"Target/label mismatch {split}:{key}")
            query = row.get("query") or ""
            if key not in groups:
                vp = VP.search(query)
                h, w = (int(vp.group(1)), int(vp.group(2))) if vp else (0, 0)
                groups[key] = {"n": 0, "rank": None, "h": h, "w": w,
                               "il": len(query.split("[INST]")[-1] if "[INST]" in query else query),
                               "nd": query.count("] "), "top": [], "vis": 0, "tags": set(),
                               "b": [0] * 7, "u": [set() for _ in KS], "seen": {}, "pos_rows": 0}
            group = groups[key]
            group["n"] += 1
            if uid in group["seen"] and group["seen"][uid] != label:
                raise ValueError(f"Conflicting duplicate UID labels {split}:{key}:{uid}")
            group["seen"][uid] = label
            if label:
                group["pos_rows"] += 1
                group["rank"] = min(group["rank"] or rank, rank)
            bisect.insort(group["top"], (rank, score))
            del group["top"][10:]
            ed = row.get("elem_dict") or {}
            if isinstance(ed, str):
                ed = json.loads(ed)
            if not isinstance(ed, dict):
                raise ValueError(f"Invalid element dictionary {split}:{key}")
            if ed.get("tag"):
                group["tags"].add(ed["tag"])
            visible, status = bbox_visible(ed.get("bbox"), group["w"], group["h"])
            stats[f"bbox_{status}"] += 1
            group["vis"] += int(visible)
            for j, K in enumerate(KS):
                if rank <= K:
                    group["b"][j] += 1
                    group["u"][j].add(uid)
            stats["candidate_records"] += 1
    turns, feats, scores, costs = [], [], [], []
    for (demo, turn), group in groups.items():
        pr = group["rank"] or 0
        turns.append([demo, sites.get(demo, ""), turn, group["n"], pr, int(pr > 0),
                      group["il"], group["nd"], group["h"], group["w"],
                      *[int(pr > 0 and pr <= K) for K in KS]])
        costs.append([demo, turn, *group["b"], *map(len, group["u"])])
        if (demo, turn) in targets:
            stats["element_steps_with_pool"] += 1
            stats["multi_positive_steps"] += int(group["pos_rows"] > 1)
            if group["h"] <= 0 or group["w"] <= 0:
                raise ValueError(f"Missing viewport on official element step {split}:{demo}/{turn}")
        # Non-element records have no policy role; keep their tables for explicit denominators.
        ratio = round(group["vis"] / group["n"], 6) if group["w"] > 0 and group["h"] > 0 else 0.0
        feats.append([demo, turn, ratio, len(group["tags"])])
        top = [s for _, s in group["top"]]
        stats["signed_top10_proxy_steps"] += int(any(s < 0 for s in top))
        # Preserve the v3.6 formula; signed scores do not define Shannon entropy.
        total = sum(top) or 1e-12
        ent = -sum((s / total) * math.log(max(s / total, 1e-12)) for s in top if s > 0)
        s1, s2 = top[0], top[1] if len(top) > 1 else 0.0
        values = (s1, s2, s1 - s2, ent, sum(top) / len(top))
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Nonfinite score feature {split}:{demo}/{turn}")
        scores.append([demo, turn, *[round(v, 6) for v in values]])
    write_table(out / f"turns2_{split}.csv.gz",
                ["demo", "website", "turn", "n_cand", "pos_rank", "has_pos", "instr_len", "ndlg", "vp_h", "vp_w", *[f"cov{K}" for K in KS]], turns)
    write_table(out / f"feats16_{split}.csv.gz", ["demo", "turn", "vis_ratio", "tag_div"], feats)
    write_table(out / f"score_feats_{split}.csv.gz", ["demo", "turn", "s1", "s2", "gap", "ent10", "mean10"], scores)
    write_table(out / f"rank_counts_{split}.csv.gz", ["demo", "turn", *[f"b{K}" for K in KS], *[f"u{K}" for K in KS]], costs)
    runtime.write_json(out / f"official_elements_{split}.json", [
        {"demo": demo, "turn": turn, **target} for (demo, turn), target in targets.items()])
    runtime.write_json(out / f"target_trace_{split}.json", {demo: sorted(uids) for demo, uids in traced.items()})
    stats["official_element_steps"] = len(targets)
    stats["official_element_steps_without_pool"] = len(set(targets) - set(groups))
    after = {str(path): runtime.sha256(path) for path in (candidates, source_csv)}
    if before != after:
        raise RuntimeError(f"Raw inputs changed while constructing {split}")
    return {"counts": dict(stats), "sources": after}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split in args.splits:
        summaries[split] = build(args.raw, args.out, split)
        print(split, summaries[split]["counts"], flush=True)
    runtime.write_json(args.out / "input_audit.json", {"bbox_rule": "signed finite numbers; viewport intersection",
                       "score_tie_rule": "rank then retrieval-score ascending, matching existing v3.6 feature definition",
                       "ent10_rule": "v3.6 numeric score proxy preserved; not probability entropy for signed scores; see ENT10_SPEC.md",
                       "ent10_formula": "d=sum(top10) unless exactly zero, then 1e-12; -sum((s/d)*ln(max(s/d,1e-12)) for s>0)",
                       "cost_rule": "all records with rank<=K; unique UIDs reported separately", "splits": summaries})


if __name__ == "__main__":
    main()
