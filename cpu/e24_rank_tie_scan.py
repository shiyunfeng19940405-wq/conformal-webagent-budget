# -*- coding: utf-8 -*-
"""E24：官方 rank 并列边界全量重扫 + 无池记录登记（v3.6 元素总体）

Q107/B1 修复：
  ①官方元素动作筛选（与 load_elem_keys 同源——旧版扫的是宽候选总体）；
  ②覆盖事件＝**存在正例候选行**（旧版仅在唯一正例行时计数——官方元素总体中
    合法多正例重复记录按"目标 UID 存在事件"计，重复行不再漏计）；
  ③登记多正例步、重复 UID 步与冲突检查；
  ④口径声明：成本＝候选**记录条数**（重复 UID 计入处理量）；集合事件＝唯一
    目标 UID 的存在事件（Q105 分开定义——不去重、不触发重训）。
本包只写当前运行目录，不读取历史产物。通过 run.py 执行。
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as U
import config as C

KS = [5, 10, 20, 50]


def scan(split):
    if not isinstance(split, str) or not re.fullmatch(r"(?:valid|train|test_web)", split):
        raise ValueError("split must be one of: valid, train, test_web")
    elem = U.load_elem_keys(split)[0]                     # Q107/B1①：元素筛选
    agg = {K: {"field_covered": 0, "stable_covered": 0, "tie_overflow_turns": 0,
               "mismatch_turns": 0} for K in KS}
    mism_examples = []
    multi_pos_turns, dup_uid_conflicts = 0, 0
    dup_uid_turns, dup_uid_label_conflicts = 0, 0          # Q108/P2-13：全池重复 UID 登记
    buf, cur = [], None
    seen_keys = set()
    n_turns_pos, n_cand, n_elem_turns = 0, 0, 0

    def flush():
        nonlocal n_turns_pos, multi_pos_turns, dup_uid_conflicts, n_elem_turns
        nonlocal dup_uid_turns, dup_uid_label_conflicts
        if not buf:
            return
        if (cur[0], cur[1]) not in elem:                  # 非元素动作 turn：整组跳过
            return
        n_elem_turns += 1
        tgt_rows = [(rk, sq, uid) for rk, sq, lab, uid in buf if lab == 1]
        uids = {u for _, _, u in tgt_rows}
        if len(tgt_rows) > 1:
            multi_pos_turns += 1
            if len(uids) > 1 or len({rk for rk, _, _ in tgt_rows}) > 1:
                dup_uid_conflicts += 1                    # 重复正例但 UID/rank 冲突（应为 0）
        # Q108/R3：全池重复 UID 登记（含负例行）；标签冲突按 **UID** 计数（非按标签切换次数）
        all_uids = [u for _, _, _, u in buf]
        uid_labs = {}
        for rk, sq, lab, u in buf:
            uid_labs.setdefault(u, set()).add(lab)
        if len(all_uids) != len(set(all_uids)):
            dup_uid_turns += 1
        dup_uid_label_conflicts += sum(1 for u, ls in uid_labs.items() if len(ls) > 1)  # 冲突 UID 数（应为 0）
        if tgt_rows:                                      # 存在正例候选行 → 计入覆盖事件
            n_turns_pos += 1
        for K in KS:
            cnt = sum(1 for rk, sq, lab, uid in buf if rk <= K)
            if cnt > K:
                agg[K]["tie_overflow_turns"] += 1
            if tgt_rows:
                # field 口径：任一正例行 rank≤K；stable 口径：任一正例行进前 K（同 UID 取最小位置）
                f = any(rk <= K for rk, _, _ in tgt_rows)
                s_ = any(sum(1 for rk2, sq2, _, _ in buf if (rk2, sq2) < (rk, sq)) < K
                         for rk, sq, _ in tgt_rows)
                agg[K]["field_covered"] += int(f)
                agg[K]["stable_covered"] += int(s_)
                if f != s_:
                    agg[K]["mismatch_turns"] += 1
                    if len(mism_examples) < 20:
                        tr = min(rk for rk, _, _ in tgt_rows)
                        sp = min(sum(1 for rk2, sq2, _, _ in buf
                                     if (rk2, sq2) < (rk, sq)) for rk, sq, _ in tgt_rows)
                        mism_examples.append({"demo": cur[0], "turn": cur[1], "K": K,
                                              "target_rank_field_min": tr,
                                              "stable_pos_min_zero_based": sp,   # Q108/R3：零起位置（严格先于目标的行数）
                                              "n_rank_le_K": cnt,
                                              "n_pos_rows": len(tgt_rows)})

    with open(os.path.join(C.BASE, "candidates", f"{split}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            n_cand += 1
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["demo_name"].split("_")[-1], int(r["turn_index"]))
            if cur is not None and key != cur:
                flush()
                seen_keys.add(cur)
                if key in seen_keys:
                    raise ValueError(f"Candidate stream has noncontiguous step {key}")
                buf = []
            cur = key
            buf.append((int(r["rank"]), len(buf), int(r["label"]), r.get("uid", "")))
    flush()
    out = {"split": split, "population": "官方元素动作总体（load_elem_keys 筛选，Q107/B1）",
           "n_candidate_rows_all": n_cand, "n_elem_turns_with_pool": n_elem_turns,
           "n_elem_turns_with_positive": n_turns_pos,
           "multi_positive_row_turns": multi_pos_turns,
           "multi_pos_uid_or_rank_conflicts": dup_uid_conflicts,
           "dup_uid_turns_all_pool": dup_uid_turns,           # Q108/P2-13：全池重复 UID 步数（含负例）
           "dup_uid_label_conflicts": dup_uid_label_conflicts,  # 同 UID 标签冲突（应为 0）
           "per_K": {str(K): {**v, "field_minus_stable": v["field_covered"] - v["stable_covered"]}
                     for K, v in agg.items()},
           "mismatch_examples": mism_examples,
           "rule": "覆盖事件＝存在正例候选行（唯一目标 UID 存在事件；多正例重复行按任一行达标即覆盖，"
                   "Q107/B1）；field=字段 rank≤K（并列多取）；stable=(rank,行序) 稳定排序前 K 行；"
                   "成本口径＝候选记录条数（重复 UID 计入处理量）——与 |C|（唯一 UID 数）区分（Q105）",
           "source": "this run's raw candidates and prepared official element keys"}
    path = C.out_json(f"e24_rank_tie_scan_{split}_elem_v2.json")
    U.save_json(path, out, "e24_rank_tie_scan.py",
                {"split": split, "rev": "Q107/B1: 元素筛选+存在事件+重复正例登记；旧产物冻结不动"})
    print(split, "元素有池 turn:", n_elem_turns, "| 含正例:", n_turns_pos,
          "| 多正例行 turn:", multi_pos_turns, "| 正例冲突:", dup_uid_conflicts,
          "| 全池重复 UID turn:", dup_uid_turns, "| 标签冲突:", dup_uid_label_conflicts,
          "| field−stable@K:", {K: agg[K]["field_covered"] - agg[K]["stable_covered"] for K in KS},
          "| tie_overflow@K:", {K: agg[K]["tie_overflow_turns"] for K in KS})


def all55():
    """train：官方 CSV 元素步骤键 − 有池记录键 = 无池步骤，逐条登记。"""
    elem, _ = U.load_elem_keys("train")
    import pandas as pd
    t2 = pd.read_csv(C.feature_file("turns2_train.csv.gz"), usecols=["demo", "turn"])
    pool = set(zip(t2.demo.str.split("_").str[-1], t2.turn.astype(int)))
    missing = sorted(elem - pool)
    out = {"n_csv_element_keys": len(elem), "n_pool_keys": len(pool & elem),
           "n_pool_keys_all_actions": len(pool),
           "n_missing": len(missing),
           "missing_steps": [{"demo": d, "turn": t} for d, t in missing],
           "note": "无池记录步骤（官方 CSV 有元素动作、候选文件无对应 turn 记录）；"
                   "处置=单列登记不作失败计（v3.6 §4.2），若纳入官方全分母口径另算"}
    U.save_json(C.out_json("e24_rank_tie_scan_nopool55_v2.json"), out,
                "e24_rank_tie_scan.py",
                {"rev": "Q108/R3: 产物 v2（冻结件 e24_rank_tie_scan_nopool55.json 不动）"})
    print("无池步骤登记：", out["n_missing"])


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "valid"
    if arg in ("valid", "train", "test_web"):
        scan(arg)
    elif arg == "all55":
        all55()
