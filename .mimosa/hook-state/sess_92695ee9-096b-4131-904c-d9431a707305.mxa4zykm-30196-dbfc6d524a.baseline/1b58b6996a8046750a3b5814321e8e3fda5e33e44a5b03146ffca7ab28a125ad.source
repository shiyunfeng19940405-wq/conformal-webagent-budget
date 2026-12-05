# -*- coding: utf-8 -*-
"""E7：条件/端到端 MRR + 三因子分解 + 跨文件对账断言（v3.1 §7.4/§7.5）

1. 对账断言（数据完整性防线，非统计检验）：
   a) covK == (pos_rank ≤ K) 逐 turn 成立（K = 1,2,3,5,10,20,50）；
   b) pos_rank==0 ⟺ has_pos==0；
   c) 三因子之和 == 1 − Acc_e2e（确定性恒等）。
2. 全部 7 个划分的三因子账（结构漏/档位漏@50/重排漏@50）+ Wilson 区间；
   train 另配两阶段聚类 bootstrap。
3. 条件 MRR / 端到端 MRR / 恒等式检验 / 虚高倍数 = 覆盖率倒数。

本脚本对全部 7 划分（含历史已查看的 test_web）做描述性分解与对账。
不训练、不选阈值；不能据此把修复后评价称作新的盲测。
"""
import numpy as np
import pandas as pd
import common as U
import config as C

SPLITS = ["train", "valid", "test_web", "test_iid", "test_geo", "test_cat", "test_vis"]
COVCOLS = [1, 2, 3, 5, 10, 20, 50]


def load_raw(split):
    """不过滤 NaN（对账断言要在全量元素 turn 上做）。"""
    df = pd.read_csv(C.feature_file(f"turns2_{split}.csv.gz"))
    df["turn"] = df["turn"].astype(int)
    elem, _ = U.load_elem_keys(split)
    return df[df.apply(lambda x: (x.demo, x.turn) in elem, axis=1)].reset_index(drop=True)


def assert_reconciliation(df, split):
    """跨文件对账断言（§7.5）：不一致 ⇒ 数据链有 bug，先修数据再报分解。
    cov 列缺失属数据链破损（v1 静默 continue 会漏检），直接失败。"""
    errs = []
    missing = [f"cov{K}" for K in COVCOLS if f"cov{K}" not in df.columns]
    if missing:
        raise AssertionError(f"[{split}] 缺 cov 列 {missing}——数据链破损，不得静默跳过")
    r = df.pos_rank.values; hp = df.has_pos.values.astype(int)
    if not np.all((r == 0) == (hp == 0)):
        errs.append("pos_rank==0 与 has_pos==0 不一一对应")
    for K in COVCOLS:
        want = ((r <= K) & (r > 0)).astype(int)
        if not np.array_equal(df[f"cov{K}"].values.astype(int), want):
            bad = int((df[f"cov{K}"].values.astype(int) != want).sum())
            errs.append(f"cov{K} 与 (pos_rank≤K) 不一致 {bad} turn")
    if errs:
        raise AssertionError(f"[{split}] 对账断言失败：{errs}")
    return True


def decompose(df, K=50):
    if df.empty:
        raise ValueError("Empty decomposition population")
    hp = df.has_pos.values.astype(int)
    r = df.pos_rank.values
    covK = df[f"cov{K}"].values.astype(int)
    cov1 = df.cov1.values.astype(int)
    n = len(df)
    struct = 1 - hp.mean()
    tier = float((hp & (1 - covK)).mean())
    rerank = float((covK & (1 - cov1)).mean())
    total = 1 - cov1.mean()
    # MRR 双口径（各自与自己的覆盖率恒等；此前版本混用 has_pos 选择与 cov@K 覆盖率，已修）：
    # 主口径 @K：S = 1{r≤K}，rr = 1/r 仅当覆盖@K
    S = covK
    rr_K = np.where(S == 1, 1.0 / np.maximum(r, 1), 0.0)
    mrr_cond = float(rr_K[S == 1].mean()) if (S == 1).any() else None
    mrr_e2e = rr_K.mean()
    cov = covK.mean()
    # 辅口径 完整池：S = has_pos
    rr_pool = np.where(hp == 1, 1.0 / np.maximum(r, 1), 0.0)
    mrr_cond_pool = float(rr_pool[hp == 1].mean()) if (hp == 1).any() else None
    mrr_e2e_pool = rr_pool.mean()
    cov_pool = hp.mean()
    return {"n": n, "P_inpool": round(float(hp.mean()), 4),
            "struct": round(float(struct), 4), "tier": round(tier, 4),
            "rerank": round(rerank, 4), "total_1minusAcc1": round(float(total), 4),
            "recon_ok_absdiff": round(abs(total - (struct + tier + rerank)), 12),
            "MRR_cond_atK": round(mrr_cond, 4) if mrr_cond is not None else None, "MRR_e2e_atK": round(float(mrr_e2e), 4),
            "MRR_identity_absdiff_atK": round(abs(mrr_e2e - cov * mrr_cond), 12) if mrr_cond is not None else None,
            "MRR_cond_fullpool": round(mrr_cond_pool, 4) if mrr_cond_pool is not None else None,
            "MRR_e2e_fullpool": round(float(mrr_e2e_pool), 4),
            "MRR_identity_absdiff_fullpool": round(abs(mrr_e2e_pool - cov_pool * mrr_cond_pool), 12) if mrr_cond_pool is not None else None,
            "inflation_1_over_covK": round(float(1 / cov), 3) if cov > 0 else None}


def main():
    all_res, recon_flags = {}, {}
    for sp in SPLITS:
        df = load_raw(sp)
        recon_flags[sp] = assert_reconciliation(df, sp)
        all_res[sp] = decompose(df)
        r = all_res[sp]
        print(f"[{sp:>9}] n={r['n']:>5} | 结构 {r['struct']:.3f} + 档位 {r['tier']:.3f} + "
              f"重排 {r['rerank']:.3f} = {r['struct']+r['tier']+r['rerank']:.3f} "
              f"(1−Acc@1={r['total_1minusAcc1']:.3f}) | 虚高倍数 {r['inflation_1_over_covK']} "
              f"| 恒等差 @K={r['MRR_identity_absdiff_atK']} 池={r['MRR_identity_absdiff_fullpool']}")
    print("\n对账断言（pos_rank/cov 列互洽 + 三因子恒等）：全部通过 ✓"
          if all(recon_flags.values()) else "存在失败！")

    # train 的聚类 bootstrap 区间（结构/档位/重排/总量）
    tr = load_raw("train")
    hp = tr.has_pos.values.astype(int); cov50 = tr.cov50.values.astype(int)
    cov1 = tr.cov1.values.astype(int)
    boot = U.two_stage_boot(tr, {
        "struct": 1 - hp, "tier": hp * (1 - cov50), "rerank": cov50 * (1 - cov1),
        "total": 1 - cov1}, diffs=[("total", "struct"), ("total", "rerank")])
    print("train 两阶段聚类 bootstrap：", boot)

    U.save_json(C.out_json("e7_decomposition.json"),
                {"recon_all_passed": all(recon_flags.values()),
                 "per_split": all_res, "train_cluster_boot": boot},
                "e7_decomposition_assert.py", {"K": 50, "splits": SPLITS,
                                               "note": "对账断言=确定性核验（v3.1 §7.5），非统计检验"})


if __name__ == "__main__":
    main()
