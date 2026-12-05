# -*- coding: utf-8 -*-
"""E3b：概率校准诊断（v3.1 §10.4.1 —— 为什么不能用面值概率构造集合）

在 EVAL 20 站上诊断打分器面值 p̃(K)（cummax 后）：
  主诊断量：Cox calibration slope（logit 尺度回归斜率，β<1 即过度自信；网站聚类 bootstrap 区间）
  辅：可靠性图（10 等宽桶，PNG）、ECE、Hosmer-Lemeshow（聚类下偏松，如实标注）
对 4 个档位各出一份，主报告 K=50。
"""
import os
import numpy as np
import common as U
import config as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            rows.append((np.nan, np.nan, 0)); continue
        rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    ece = sum(n * abs(pp - yy) for pp, yy, n in rows if n > 0) / max(1, len(p))
    return rows, float(ece)


def hosmer_lemeshow(p, y, bins=10):
    """HL 统计量；df = 有效桶数 − 2（v1 固定 bins−2，跳过 <2 样本桶时自由度虚高、p 偏小）。"""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    stat, used = 0.0, 0
    for b in range(bins):
        m = idx == b
        if m.sum() < 2:
            continue
        obs = y[m].sum(); exp = p[m].sum()
        var = (p[m] * (1 - p[m])).sum()
        if var > 0:
            stat += (obs - exp) ** 2 / var
            used += 1
    if used <= 2:
        return float(stat), None, None, used
    df = used - 2
    return float(stat), float(chi2_dist.sf(stat, df)), df, used


def main():
    tr = U.load_split("train", feats="F16")
    (fit, cal, ev), _ = U.site_split(tr)
    models = U.fit_scorers(fit)
    P = U.predict_ptilde(models, ev)                 # cummax 后面值
    y_by_K = {K: ev[f"cov{K}"].values.astype(float) for K in C.KS}

    res = {}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for j, K in enumerate(C.KS):
        p = P[:, j]; y = y_by_K[K]
        slope = U.cox_slope(y, p, df=ev, B=500, seed=11)
        rows, ece = reliability(p, y)
        hl_stat, hl_p, hl_df, hl_used = hosmer_lemeshow(p, y)
        res[f"K={K}"] = {"cox_slope": slope, "ece": round(ece, 4),
                         "hl_chi2": round(hl_stat, 3), "hl_p": round(hl_p, 4) if hl_p is not None else None,
                         "hl_df": hl_df, "hl_bins_used": hl_used}
        print(f"K={K:>2}: Cox slope={slope['slope']} {slope.get('slope_ci95_cluster')} "
              f"| ECE={ece:.4f} | HL p={hl_p}")
        ax = axes[j]
        xs = [r[0] for r in rows]; ys = [r[1] for r in rows]
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.scatter(xs, ys, s=np.array([r[2] for r in rows]) / 8 + 8, color="#d62728", alpha=.7)
        ax.set_title(f"K={K}  slope={slope['slope']}")
        ax.set_xlabel("预测概率（面值）"); ax.set_ylabel("实际覆盖频率")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.suptitle("E3 校准诊断：面值概率 vs 实际覆盖（EVAL 20 站；对角线=完美校准）")
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUT, "e3_reliability.png"), dpi=200, bbox_inches="tight")
    print("[saved] e3_reliability.png")
    U.save_json(U.out_json("e3_calibration_diag.json"),
                {"note": "HL 检验在聚类数据下偏松，以 Cox slope 与可靠性图为主；"
                         "本诊断只说明面值不可信，不据此改模型（决策线归 e4 保形构造）",
                 **res}, "e3_calibration_diag.py", {"split_seed": C.SPLIT_SEED})


if __name__ == "__main__":
    main()
