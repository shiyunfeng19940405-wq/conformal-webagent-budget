"""Build official element-step records using direct replay indices and official screenshots."""
from collections import Counter, defaultdict
import csv
import json
import math
import re
import gpu_common as G

csv.field_size_limit(10**9)
ACTION = re.compile(r'^([A-Za-z_]+)\(')
UID = re.compile(r'uid\s*=\s*"([0-9a-f\-]{8,})"')
ELEMENT = {"click", "text_input", "submit", "change"}
NORMALIZE = {"textInput": "text_input", "paste": "text_input"}


def targets(split):
    out = {}
    with (G.RAW / "csv" / f"data_{split}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            a, u = ACTION.match((row.get("action") or "").strip()), UID.search(row.get("action") or "")
            if a and u and a.group(1) in ELEMENT:
                key = (row["demo"].split("_")[-1], int(row["turn"]))
                if key in out:
                    raise ValueError(f"Duplicate official step {key}")
                out[key] = (u.group(1), a.group(1))
    return out


def demo_dir(demo):
    options = [G.RAW / "demonstrations" / demo, G.RAW / "demonstrations" / "demonstrations" / demo,
               G.RAW / "replay" / demo]
    found = [p for p in options if (p / "replay.json").is_file()]
    if not found:
        raise FileNotFoundError(f"Official replay missing for {demo}")
    if len({G.sha(p / "replay.json") for p in found}) != 1:
        raise RuntimeError(f"Conflicting replay caches for {demo}")
    return found[0]


def build(split, demos):
    official = targets(split)
    pools = defaultdict(list)
    with (G.RAW / "candidates" / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for row_id, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["demo_name"].split("_")[-1], int(row["turn_index"]))
            if key[0] not in demos or key not in official:
                continue
            uid, label = row["uid"], int(row["label"])
            if label != int(uid == official[key][0]) or int(row["rank"]) < 1:
                raise ValueError(f"Candidate protocol violation {split}:{key}")
            if not math.isfinite(float(row["score"])):
                raise ValueError(f"Nonfinite retrieval score {split}:{key}")
            query = row.get("query") or ""
            index = query.find("Previous Turns:")
            if index >= 0:
                query = query[:index].rstrip(" -")
            pools[key].append({"rank": int(row["rank"]), "uid": uid, "label": label,
                               "score": float(row["score"]), "doc": (row.get("doc") or "")[:1200],
                               "query": query, "record_id": row_id})
    recs, replay_cache, stats = [], {}, Counter()
    stats["official_element_steps_in_subset"] = sum(d in demos for d, _ in official)
    stats["official_element_steps_without_pool"] = sum(d in demos and (d, t) not in pools for d, t in official)
    for (demo, turn), pool in pools.items():
        if not any(c["label"] for c in pool):
            stats["no_target_in_pool_excluded"] += 1
            continue
        pool.sort(key=lambda c: c["rank"])
        if demo not in replay_cache:
            folder = demo_dir(demo)
            with (folder / "replay.json").open(encoding="utf-8") as stream:
                replay_cache[demo] = (folder, json.load(stream)["data"])
        folder, events = replay_cache[demo]
        if not 0 <= turn < len(events):
            raise IndexError(f"Official turn out of range {demo}/{turn}")
        event = events[turn]
        action = event.get("action") or {}
        args = action.get("arguments") or {}
        uid = (((args.get("element") or {}).get("attributes") or {}).get("data-webtasks-id"))
        if event.get("type") != "browser" or uid != official[(demo, turn)][0]:
            raise ValueError(f"Official turn/target mismatch {demo}/{turn}")
        if NORMALIZE.get(action.get("intent"), action.get("intent")) != official[(demo, turn)][1]:
            raise ValueError(f"Official action mismatch {demo}/{turn}")
        shot_ref = (event.get("state") or {}).get("screenshot")
        if not isinstance(shot_ref, str) or not re.fullmatch(r"screenshot-\d+-\d+\.png", shot_ref):
            raise ValueError(f"Missing/noncanonical official screenshot {demo}/{turn}: {shot_ref}")
        shot = folder / "screenshots" / shot_ref
        img = G.image(shot)
        img.close()
        if len({c["query"] for c in pool}) != 1:
            raise ValueError(f"Inconsistent step queries {demo}/{turn}")
        if not any(c["label"] == 0 for c in pool):
            raise ValueError(f"No training negatives {demo}/{turn}")
        recs.append({"demo": demo, "turn": turn, "shot_relative": str(shot.relative_to(G.RAW)).replace("\\", "/"),
                     "shot_sha256": G.sha(shot), "replay_sha256": G.sha(folder / "replay.json"),
                     "official_screenshot": shot_ref, "alignment": "direct_official_turn_index",
                     "query": pool[0]["query"], "candidates": pool, "pos_uid": uid})
        stats["included"] += 1
        stats["multi_positive_record_steps"] += int(sum(c["label"] for c in pool) > 1)
    G.keys(recs)
    if not recs:
        raise ValueError(f"Empty dataset for {split}")
    return recs, dict(stats)


def main():
    with (G.ROOT / "manifests" / "demo_subset.json").open(encoding="utf-8") as stream:
        subset = json.load(stream)
    if set(subset["train_demos"]) & set(subset["valid_demos"]):
        raise ValueError("Train/valid demo overlap")
    folder = G.fresh("data")
    sources_before = {f"{kind}/{name}": G.sha(G.RAW / kind / name) for kind, name in
                      (("candidates", "train.jsonl"), ("candidates", "valid.jsonl"), ("csv", "data_train.csv"), ("csv", "data_valid.csv"))}
    statistics = {}
    for split in ("train", "valid"):
        records, statistics[split] = build(split, set(subset[f"{split}_demos"]))
        G.write_json(folder / f"{split}_records.json", records)
    sources = {f"{kind}/{name}": G.sha(G.RAW / kind / name) for kind, name in
               (("candidates", "train.jsonl"), ("candidates", "valid.jsonl"), ("csv", "data_train.csv"), ("csv", "data_valid.csv"))}
    if sources != sources_before:
        raise RuntimeError("Raw candidate/CSV files changed during GPU record construction")
    G.write_json(folder / "build_audit.json", {"statistics": statistics, "sources": sources,
                  "alignment": "official replay data[turn_index].state.screenshot; no snapshot inference",
                  "subset_sha256": G.sha(G.ROOT / "manifests" / "demo_subset.json")})
    G.publish(folder, {**G.provenance(), "statistics": statistics, "sources": sources})
    print("02 COMPLETE", statistics, flush=True)


if __name__ == "__main__":
    main()
