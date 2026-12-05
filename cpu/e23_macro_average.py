# -*- coding: utf-8 -*-
"""E23：宏平均（先站内后站均）实现与双口径并报（v3.6 §20-16；Q107 修订版）

对象：
  A. EVAL 覆盖比较的宏口径：自适应(α=0.10 单段) vs 名义预算匹配随机混合
     vs 固定 K=20——macro 点估计＋**配对差值的宏平均重抽区间**（Q107/A2 修复：
     旧版 note 称"区间见产物 diff 字段"而该字段不存在；现直接对两臂同重抽索引
     的宏平均差做 percentile 区间）。
  B. E5 δ 的宏口径：读取本次已完成 GPU 阶段的 Oracle main 臂
     （model/fusion 两打分器）＋本次官方元素步骤。
     已知网站等站权 δ 与受限总体披露；不沿用历史站数和分母。
产物：由 run.py 发布到本次运行的 cpu/e23/，不读取历史结果。
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import common as U
import config as C

KSarr = np.array(C.KS, float)


def macro_boot_paired(df, arms, B=2000, seed=7):
    """两阶段重抽下多臂宏平均的**联合**分布（同一重抽索引同时进各臂——配对）。

    arms: {name: vals}；返回 {name: {macro, ci95_macro}} 与 {f"{a}_minus_{b}": {macro_diff,
    ci95_macro_diff}}——差区间来自同重抽的臂差分布（Q107/A2）。
    """
    if df.empty or B < 2 or any(np.asarray(x).shape != (len(df),) or not np.isfinite(x).all() for x in arms.values()):
        raise ValueError("Invalid macro bootstrap population")
    rng = np.random.default_rng(seed)
    w = df["website"].values
    na = pd.isna(w) | (w.astype(str) == "")
    key = np.where(na, "_demo::" + df["demo"].values.astype(str), w.astype(str))
    demo = df["demo"].values
    pos = np.arange(len(df))
    sd = {}
    for k in np.unique(key):
        rows = pos[key == k]
        sd[k] = {d_: rows[demo[rows] == d_] for d_ in np.unique(demo[rows])}
    sites = list(sd)
    v = {n: np.asarray(x, float) for n, x in arms.items()}
    names = list(arms)
    draws = {n: np.empty(B) for n in names}
    for b in range(B):
        pick = rng.choice(len(sites), len(sites), replace=True)
        acc = {n: [] for n in names}
        for si in pick:
            demos = list(sd[sites[si]])
            pd_ = rng.choice(len(demos), len(demos), replace=True)
            idx = np.concatenate([sd[sites[si]][demos[di]] for di in pd_])
            for n in names:
                acc[n].append(v[n][idx].mean())       # 站内均值
        for n in names:
            draws[n][b] = np.mean(acc[n])             # 被抽站等权
    out = {}
    for n in names:
        lo, hi = np.percentile(draws[n], [2.5, 97.5])
        obs_macro = float(np.mean([v[n][pos[key == k]].mean() for k in np.unique(key)]))
        out[n] = {"macro": round(obs_macro, 5),
                  "macro_bootmean": round(float(draws[n].mean()), 5),
                  "ci95_macro": [round(float(lo), 5), round(float(hi), 5)]}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            dd = draws[a] - draws[b_]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            out[f"{a}_minus_{b_}"] = {
                "macro_diff_pp": float(np.mean([((v[a] - v[b_])[pos[key == k]]).mean() for k in np.unique(key)])) * 100,
                "ci95_macro_diff_pp": [round(float(lo) * 100, 2), round(float(hi) * 100, 2)],
                "rule": "配对差区间＝同一重抽索引下两臂宏平均差的 percentile（Q107/A2）"}
    return out


def part_A():
    tr = U.load_split("train", feats="F16")
    (fit, cal, ev), _ = U.site_split(tr)
    models = U.fit_scorers(fit)
    Pcal, Peb = U.predict_ptilde(models, cal), U.predict_ptilde(models, ev)
    covcal = cal[[f"cov{K}" for K in C.KS]].values
    covmat = ev[[f"cov{K}" for K in C.KS]].values
    try:
        tau, _, _, tstat = U.tau_grid(Pcal, covcal, alpha=0.10, with_status=True)
    except RuntimeError:
        tau, tstat = float("inf"), "family_infeasible"
    sel = U.select_K(Peb, tau)
    cov_ad = covmat[np.arange(len(covmat)), sel].astype(float)
    nominal = float(KSarr[sel].mean())
    rng = np.random.default_rng(0)
    q = float(np.clip((nominal - 5.0) / 45.0, 0, 1))
    cov_mix = np.where(rng.random(len(ev)) < q, covmat[:, 3], covmat[:, 0]).astype(float)
    d = pd.DataFrame({"website": ev.website.values, "demo": ev.demo.values})
    return {"tau": U.nullable_threshold(tau), "tau_struct": U.struct_num(tau), "tau_status": tstat, "q": round(q, 3),
            "adaptive_role": "Top50 reference, calibration infeasible" if tstat == "family_infeasible" else "empirically calibrated budget policy",
            **macro_boot_paired(d, {"adaptive": cov_ad, "mixture": cov_mix,
                                    "fixedK20": covmat[:, 2].astype(float)})}


def part_B():
    """E5 δ 宏口径（Q107/A2）：Oracle main 臂 + 官方元素筛选 + 已知网站等站权。"""
    import e5_oracle_eval as E5   # 复用其 rr_arm/fusion 打分定义（同一定义源）
    oracle = json.load(open(C.gpu_file("e5_oracle_scores.json"), encoding="utf-8"))
    with open(C.gpu_file("valid_scores.json"), encoding="utf-8") as stream:
        natural = json.load(stream)
    df = E5.step_table(natural, oracle)
    dfk = df[df.site_known]                                # 已知网站受限总体，站数由本次数据给出
    out = {"n_element_scored": len(df),
           "n_missing_site": int((~df.site_known).sum()),
           "n_known_sites": int(dfk.website.nunique())}
    for col, tag in (("rr_main_fusion", "main_fusion"), ("rr_main_model", "main_model")):
        sites_ok, parts = 0, []
        for w_, g in dfk.groupby("website"):
            a, b_ = g[g.S == 1][col], g[g.S == 0][col]
            if len(a) and len(b_):
                sites_ok += 1
                parts.append(a.mean() - b_.mean())
        micro = E5.delta(col, df)
        out[tag] = {"delta_macro_known_sites": float(np.mean(parts)) if parts else None,
                    "delta_micro_full": micro,
                    "n_sites_with_both_groups": sites_ok,
                    "n_sites_single_group_excluded": int(dfk.website.nunique()) - sites_ok,
                    "population_note": "宏口径＝已知网站且两组均有样本的等站权（受限总体，"
                                       f"{sites_ok}/{dfk.website.nunique()} 站；单组站与 {int((~df.site_known).sum())} "
                                       f"缺站步不进入宏分析、微口径用本次全 {len(df)} 步）"}
    return out


def main():
    res = {"A_eval_coverage_macro": part_A(), "B_e5_delta_macro": part_B()}
    U.save_json(C.out_json("e23_macro_average_v2.json"), res, "e23_macro_average.py",
                {"rev": "Q107/A2: part_B 换 Oracle main 臂+元素筛选+受限总体披露；"
                        "part_A 补配对差值区间（旧'diff 字段'不存在）；冻结件不动"})
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
