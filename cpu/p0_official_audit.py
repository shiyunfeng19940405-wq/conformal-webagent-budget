"""Rebuild structural-miss evidence without greedy event matching or invented QC."""
from collections import Counter
from html.parser import HTMLParser
import json
import math
import re
import pandas as pd
import common as U
import config as C
from data import replay
import runtime


class UIDParser(HTMLParser):
    def __init__(self, uid):
        super().__init__(convert_charrefs=True)
        self.uid, self.found = uid, False

    def handle_starttag(self, tag, attrs):
        if dict(attrs).get("data-webtasks-id") == self.uid:
            self.found = True

    handle_startendtag = handle_starttag


def classify(event, uid, raw, demo):
    page = replay.page_name(event)
    if page is None:
        return "no_official_snapshot", {}
    number = int(re.fullmatch(r"page-(\d+)-\d+\.html", page).group(1))
    bp = replay.find(raw, demo, f"bboxes/bboxes-{number}.json")
    info = {"official_page": page}
    if bp is None:
        return "unknown_missing_bbox", info
    info["bbox_sha256"] = runtime.sha256(bp)
    with bp.open(encoding="utf-8") as stream:
        boxes = json.load(stream)
    if not isinstance(boxes, dict):
        raise ValueError(f"Invalid bbox object {bp}")
    for box in boxes.values():
        if not isinstance(box, dict) or not all(math.isfinite(float(box.get(k, 0))) for k in ("right", "bottom", "width", "height")):
            raise ValueError(f"Invalid bbox geometry {bp}")
    g = boxes.get(uid)
    if g is not None:
        action = event.get("action") or {}
        html = action.get("element_html") or ""
        tag = re.match(r"^<([a-zA-Z0-9]+)", html.strip())
        right = max((float(v.get("right", 0)) for v in boxes.values()), default=0)
        bottom = max((float(v.get("bottom", 0)) for v in boxes.values()), default=0)
        whole = bool(tag and tag.group(1).lower() in {"html", "body"})
        whole |= bool(right > 0 and bottom > 0 and float(g.get("width", 0)) >= .95 * right and float(g.get("height", 0)) >= .5 * bottom)
        info["geometry"] = g
        return ("whole_page" if whole else "on_page_not_in_pool"), info
    hp = replay.find(raw, demo, f"pages/{page}")
    if hp is None:
        return "unknown_missing_page", info
    info["page_sha256"] = runtime.sha256(hp)
    parser = UIDParser(uid)
    text, info["page_decoding"] = replay.read_html(hp)
    parser.feed(text)
    return ("in_html_not_rendered" if parser.found else "not_in_page"), info


def main():
    summaries, rows = {}, []
    for split in ("train", "valid", "test_web"):
        df = U.load_split(split)
        with open(C.feature_file(f"official_elements_{split}.json"), encoding="utf-8") as stream:
            target = {(r["demo"], r["turn"]): r for r in json.load(stream)}
        with open(C.feature_file(f"target_trace_{split}.json"), encoding="utf-8") as stream:
            trace = json.load(stream)
        local, counts, classes = {}, Counter(), Counter()
        missing = df[df.has_pos == 0]
        for item in missing.itertuples():
            t = target[(item.demo, item.turn)]
            cross = t["uid"] in trace.get(item.demo, [])
            counts["cross_turn_traceable" if cross else "untraceable"] += 1
            if item.demo not in local:
                local[item.demo] = replay.events(C.BASE, item.demo)
            events, path = local[item.demo]
            info = {}
            if events is None:
                category = "unknown_missing_replay"
            else:
                event = replay.official_event(events, item.turn, t["uid"], t["intent"])
                category, info = classify(event, t["uid"], C.BASE, item.demo)
                info["replay_sha256"] = runtime.sha256(path)
            classes[category] += 1
            rows.append({"split": split, "demo": item.demo, "turn": item.turn,
                         "uid": t["uid"], "cross_turn_traceable": cross, "category": category, **info})
        if sum(counts.values()) != len(missing) or sum(classes.values()) != len(missing):
            raise AssertionError("P0 accounting does not close")
        pool_keys = set(zip(df.demo, df.turn))
        summaries[split] = {"available_element_steps": len(df), "pool_misses": len(missing),
                            **dict(counts), "snapshot_categories_all_pool_misses": dict(classes),
                            "official_no_pool_keys": len(set(target) - pool_keys),
                            "snapshot_categories_untraceable": dict(Counter(r["category"] for r in rows if r["split"] == split and not r["cross_turn_traceable"]))}
    runtime.write_json(C.out_json("p0_step_evidence.json"), rows)
    pd.DataFrame([{k: v for k, v in r.items() if k != "geometry"} for r in rows]).to_csv(C.out_json("p0_step_evidence.csv"), index=False, encoding="utf-8-sig")
    U.save_json(C.out_json("p0_official_audit.json"), {"splits": summaries,
                "alignment": "replay.data[official turn], verified target UID and intent",
                "classification": "historical geometry heuristic on official snapshots; unknown evidence stays unknown",
                "QC": "direct alignment checked for every available replay; no independent coder agreement claimed"}, "p0_official_audit.py")


if __name__ == "__main__":
    main()
