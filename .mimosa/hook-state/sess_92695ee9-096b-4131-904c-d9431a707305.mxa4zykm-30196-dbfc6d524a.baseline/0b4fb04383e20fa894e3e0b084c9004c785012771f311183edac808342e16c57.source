# -*- coding: utf-8 -*-
"""正式实验 · 公共库：数据加载、保形构造、统计工具

理论身份备注（v3.6）：
  * lvl = ⌈(n+1)(1−α)⌉/n 的网格条件 "CAL 策略覆盖 ≥ lvl" 在形式上与
    Conformal Risk Control 的校准条件 (n·L̂+1)/(n+1) ≤ α 相同——**定位＝CRC 形式的
    经验校准规则**；CRC 定理前提（随机损失联合可交换＋最大保守动作逐单元损失 ≤α）
    在本设定【不满足】（池外/r>50 步骤恒损失），不称已具 CRC 保证；
  * 在【在池且 r≤K_max】子总体上，由引理 10.1 有事件恒等 {r ≤ K*(τ)} = {s(τ) < τ}
    （三前提：cummax 单调化、在池且 r≤50、τ>0）——该子总体上网格阈值与次序统计量
    可另做网格与分位数的数值诊断，必须保留严格边界和非有限状态；
    该诊断不建立全 CAL 的理论身份。
"""
import json, math, os
from datetime import datetime
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import config as C
out_json = C.out_json      # 别名：脚本里 U.out_json / C.out_json 均可

# ---------------- 数据加载 ----------------

@lru_cache(maxsize=None)
def load_elem_keys(split):
    """官方 data_{split}.csv 中的元素动作 (demo, turn) 集合及 intent 映射。"""
    s, it = set(), {}
    with open(C.feature_file(f"official_elements_{split}.json"), encoding="utf-8") as fh:
        for r in json.load(fh):
            k = (r["demo"], int(r["turn"]))
            if k in s:
                raise ValueError(f"Duplicate official element key {k}")
            s.add(k)
            it[k] = r["intent"]
    return s, it


def load_split(split, feats="F16"):
    """加载元素动作 turn 表并合并特征。

    feats="F16"：需本次 prepared 内的 score_feats 与 feats16；七个划分均可用。
    feats="F5" ：只用 turns2 内置 5 特征（全划分可用，test_web 诊断用）。
    返回列：demo, website, turn, n_cand, pos_rank, has_pos, cov1..cov50 + 特征列。
    非有限特征即失败，不静默 dropna。4 列 intent 来源于官方当前动作类型，
    问题限定为给定动作类型的元素定位；12 列去 intent 消融另行计算。
    """
    df = pd.read_csv(C.feature_file(f"turns2_{split}.csv.gz"))
    df["turn"] = df["turn"].astype(int)
    cols = list(C.BASE5)
    if feats == "F16":
        sf = pd.read_csv(C.feature_file(f"score_feats_{split}.csv.gz"))
        f16 = pd.read_csv(C.feature_file(f"feats16_{split}.csv.gz"))
        sf["turn"] = sf["turn"].astype(int); f16["turn"] = f16["turn"].astype(int)
        df = df.merge(sf, on=["demo", "turn"], how="left", validate="one_to_one").merge(
            f16, on=["demo", "turn"], how="left", validate="one_to_one")
        elem, it = load_elem_keys(split)
        df = df[df.apply(lambda x: (x.demo, x.turn) in elem, axis=1)].copy()
        df["intent"] = [it.get((d, t), "") for d, t in zip(df.demo, df.turn)]
        for c in C.INTENT:
            df[c] = (df["intent"] == c[len("intent_"):]).astype(int)
        cols = C.F16
    elif feats == "F5":
        elem, _ = load_elem_keys(split)
        df = df[df.apply(lambda x: (x.demo, x.turn) in elem, axis=1)].copy()
    else:
        raise ValueError(f"Unknown feature protocol: {feats}")
    if df.duplicated(["demo", "turn"]).any():
        raise ValueError("Duplicate input step keys")
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite features; refusing silent row deletion")
    return df.reset_index(drop=True)


def site_split(tr, seed=C.SPLIT_SEED):
    """sorted 非空站表，种子洗牌；按冻结比例划分，缺站不进入方法线。"""
    sites = sorted([w for w in tr.website.unique() if isinstance(w, str) and w])
    rng = np.random.default_rng(seed)
    rng.shuffle(sites)
    n1 = round(C.SPLIT_FRACS[0] * len(sites)); n2 = round(C.SPLIT_FRACS[1] * len(sites))
    fitw, calw, evw = set(sites[:n1]), set(sites[n1:n1 + n2]), set(sites[n1 + n2:])
    fit = tr[tr.website.isin(fitw)].reset_index(drop=True)
    cal = tr[tr.website.isin(calw)].reset_index(drop=True)
    ev = tr[tr.website.isin(evw)].reset_index(drop=True)
    return (fit, cal, ev), (fitw, calw, evw)


# ---------------- 打分器与策略 ----------------

def fit_scorers(fit, feats=C.F16, seed=0):
    """对每个 K∈𝕂 训练 HistGBM(cov{K})，返回模型字典。"""
    if fit.empty or not np.isfinite(fit[feats].to_numpy(dtype=float)).all():
        raise ValueError("Empty or nonfinite FIT")
    return {K: HistGradientBoostingClassifier(max_iter=400, random_state=seed).fit(
        fit[feats].values, fit[f"cov{K}"].values) for K in C.KS}


def predict_ptilde(models, df, feats=C.F16):
    """返回 cummax 嵌套后的打分矩阵 p̃(K)（列序 = KS）。"""
    if df.empty:
        return np.empty((0, len(C.KS)))
    P = np.maximum.accumulate(np.column_stack([
        probability_one(models[K], df[feats].values) for K in C.KS]), axis=1)
    return P


def probability_one(model, X):
    if not np.isfinite(np.asarray(X, dtype=float)).all():
        raise ValueError("Nonfinite prediction features")
    classes = np.asarray(model.classes_)
    if len(classes) == 1:
        return np.full(len(X), float(classes[0] == 1))
    pos = np.flatnonzero(classes == 1)
    if not len(pos):
        return np.zeros(len(X))
    values = model.predict_proba(X)[:, pos[0]]
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid predicted probabilities")
    return values


def select_K(ptilde, tau):
    """最小达标档索引（0..3 ↔ K=5..50），无达标档回退 3。"""
    ptilde = np.asarray(ptilde, dtype=float)
    validate_probabilities(ptilde)
    if math.isnan(float(tau)):
        raise ValueError("NaN threshold")
    sel = np.full(ptilde.shape[0], 3, dtype=int)
    for j in (3, 2, 1, 0):
        sel[ptilde[:, j] >= tau] = j
    return sel


def nonconformity(ptilde, pos_rank, has_pos):
    """引理 10.1 的非一致性分数 s = p̃(K₋(r))（v3.1 §5.1 分段表）。

    r≤5→0；5<r≤10→p̃(5)；10<r≤20→p̃(10)；20<r≤50→p̃(20)；r>50（含不在池）→p̃(50)。
    注意（Q108/R3 收敛表述）：r>K_max 组的 {s<τ} ≠ 覆盖（引理不适用），该组由全分母
    账登记并由门控作兜底处置（非"接管保证"）；事件恒等式 {r≤K*(τ)}={s<τ} 只在
    【在池且 r≤K_max】子总体按引理三前提成立（cummax 单调化、在池且 r≤50、τ>0）——
    旧句"在池子总体上等价性精确成立"废止（Q99 起引理带前提）。
    """
    r = np.where(np.asarray(has_pos) == 1, np.asarray(pos_rank), np.inf)
    s = np.full(len(r), ptilde[:, 3], dtype=float)   # 默认/外推：p̃(K_max)
    s[(r > 20) & (r <= 50)] = ptilde[(r > 20) & (r <= 50), 2]
    s[(r > 10) & (r <= 20)] = ptilde[(r > 10) & (r <= 20), 1]
    s[(r > 5) & (r <= 10)] = ptilde[(r > 5) & (r <= 10), 0]
    s[r <= 5] = 0.0
    return s


# ---------------- 阈值构造 ----------------

def crc_level(n, alpha):
    """⌈(n+1)(1−α)⌉/n：CRC 形式的经验校准水平，非已建立的风险保证。"""
    validate_alpha(alpha)
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("CAL size must be a positive integer")
    return math.ceil((n + 1) * (1 - alpha)) / n


def validate_alpha(alpha):
    if not math.isfinite(float(alpha)) or not 0 < float(alpha) < 1:
        raise ValueError("alpha must be finite and strictly between zero and one")


def validate_probabilities(P):
    if P.ndim != 2 or P.shape[1] != len(C.KS):
        raise ValueError("Expected an n by four score matrix")
    if not np.isfinite(P).all() or (P < 0).any() or (P > 1).any():
        raise ValueError("Scores must be finite probabilities")
    if (np.diff(P, axis=1) < 0).any():
        raise ValueError("Scores must be cummax nested")


def tau_grid(Pcal, covcal, alpha=C.ALPHA2, with_status=False):
    """最小网格 τ（步长 0.001）使 CAL 策略覆盖 ≥ crc_level(n,α)——三分状态（Q107/C2）：

    - grid_satisfied：网格内达标，返回 (τ, lvl, cov)（τ 有限）——与 s2h 历史行为一致；
    - fallback_top50_satisfied：网格全不达标，但 τ=+∞（全 Top-50 动作，等价空集回退 K=50）
      的 CAL 覆盖 ≥ lvl —— 返回 (inf, lvl, cov50)。注意现行网格含 1.0，τ=1 时 p̃ 恰=1.0
      的行会选更小档，故 1.0 ≠ 全回退；全回退须显式 τ=+∞；
    - family_infeasible：全 Top-50 仍不达标——RuntimeError（保持历史异常协议）。
    兼容性：默认三值返回不变；tau=inf 即回退态信号（调用方需区分 inf+异常：异常仍抛、
    inf 正常返回——各调用方的三分支改造见 Q107 修改清单）。with_status=True 返回四元组。
    """
    Pcal = np.asarray(Pcal, dtype=float)
    covcal = np.asarray(covcal)
    validate_alpha(alpha)
    validate_probabilities(Pcal)
    if covcal.shape != Pcal.shape or not np.isin(covcal, [0, 1]).all():
        raise ValueError("Coverage labels must have the score matrix shape and be binary")
    if (np.diff(covcal.astype(int), axis=1) < 0).any():
        raise ValueError("Coverage labels must be nested")
    n = len(covcal)
    if n == 0:
        raise RuntimeError("tau grid 不可校准：CAL 为空（n=0，not_calibrable）——"
                           "先于 crc_level 检查，避免除零（Q108/P2-8）")
    lvl = crc_level(n, alpha)
    rows = np.arange(n)
    for t in np.round(np.arange(0, 1.0001, 0.001), 3):
        cov = covcal[rows, select_K(Pcal, t)].mean()
        if cov >= lvl:
            return (float(t), lvl, float(cov), "grid_satisfied") if with_status else (float(t), lvl, float(cov))
    # 网格端点不足 ≠ 集合族不可行：先试 τ=+∞（全 Top-50）
    cov50 = float(covcal[:, 3].mean())
    if cov50 >= lvl:
        return (float("inf"), lvl, cov50, "fallback_top50_satisfied") if with_status \
            else (float("inf"), lvl, cov50)
    raise RuntimeError(f"tau grid 家族不可行：全 Top-50 CAL 覆盖 {cov50:.4f} < lvl {lvl:.4f}"
                       f"（family_infeasible——与'网格端点不足'区分）")


def gate_threshold(gin, alpha):
    """门控阈值统一构造（Q107/C2——替代各脚本内联 ⌊(n+1)α⌋ 次序统计量）。

    k1 = floor((n+1)α)：
    - k1=0（小样本/低 α）→ ("no_threshold", -inf)：**不拦截（全放行）**并登记状态——
      强行取 gin[0] 会使风险上界 1/(n+1) 超过名义 α；gin[-1] 负索引取最大值同错；
    - 正常 → ("ok", gin[k1-1])。
    返回 (status, c_gate)；调用方 killed = (g < c_gate)（c_gate=-inf 时自然全 False）。
    """
    validate_alpha(alpha)
    gin = np.asarray(gin, dtype=float)
    if gin.ndim != 1 or not np.isfinite(gin).all() or (gin < 0).any() or (gin > 1).any():
        raise ValueError("Gate calibration scores must be finite probability vectors")
    gin = np.sort(gin)
    if len(gin) == 0:
        return "no_cal_pos", float("-inf")   # 无在池校准样本：不发阈值、不拦截
    k1 = int(np.floor((len(gin) + 1) * alpha))
    if k1 < 1:
        return "no_threshold", float("-inf")
    return "ok", float(gin[k1 - 1])


def struct_num(x):
    """JSON 安全编码：可能为 ±∞ 的阈值字段写入 {"kind","value"}（Q107/C2）。

    save_json(allow_nan=False) 拒绝裸 Infinity/NaN——写入方须先经此函数编码。
    """
    x = float(x)
    if math.isnan(x):
        raise ValueError("NaN is an input error, not a threshold state")
    if x == float("inf"):
        return {"kind": "pos_inf", "value": None}
    if x == float("-inf"):
        return {"kind": "neg_inf", "value": None}
    return {"kind": "finite", "value": x}


def tau_orderstat(scores, alpha=C.ALPHA2):
    """split conformal 次序统计量：{s_i} 的第 ⌈(n+1)(1−α)⌉ 个最小值。
    k>n（小 n 低 α）时返回 +∞（集合全兜底，保守侧）——v1 直接越界。"""
    validate_alpha(alpha)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration score vector")
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    if k > len(scores):
        return float("inf")
    return float(np.sort(scores)[k - 1])


# ---------------- 统计工具 ----------------

def wilson(p_hat, n, z=1.959963984540054):
    """Wilson score 95% 区间（比例量统一用这个，不用 Wald）。"""
    if n <= 0 or not math.isfinite(float(p_hat)) or not 0 <= p_hat <= 1:
        raise ValueError("Wilson interval requires a nonempty valid proportion")
    den = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / den
    half = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def holm(pvals):
    """Holm 逐步校正：返回 (校正后 p, 是否拒绝 at 0.05)。"""
    p = np.asarray(pvals, dtype=float); m = len(p)
    order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj, adj <= 0.05


def two_stage_boot(df, colvals, B=C.BOOT_B, seed=C.BOOT_SEED, diffs=None):
    """两阶段配对聚类 bootstrap（网站→demo；turn 不重抽）。

    colvals: dict[name → ndarray(df 长)]；diffs: [(name_a, name_b)] 额外输出差值区间。
    返回 {name: {mean, ci95, se}} + {f"{a}_minus_{b}": {...}}。
    缺失 website 的行（2026-09-12 修正：v1 的 groupby 会静默丢弃）按"各自 demo 成一个
    伪站"参与重抽——均值与 CI 的人群由此保持一致（v1 的 CI 少掉这些行）。
    """
    if df.empty or B < 2:
        raise ValueError("Bootstrap requires nonempty data and B>=2")
    for values in colvals.values():
        if np.asarray(values).shape != (len(df),) or not np.isfinite(values).all():
            raise ValueError("Bootstrap values must be finite and align with the step table")
    rng = np.random.default_rng(seed)
    # 站键：website 缺失/为空的行 → 每条 demo 一个伪站（demo 级重抽，不与已知站合并）
    w_arr = df["website"].values
    na = pd.isna(w_arr) | (w_arr.astype(str) == "")
    site_key = np.where(na, "_demo::" + df["demo"].values.astype(str), w_arr.astype(str))
    demo_arr_all = df["demo"].values
    pos = np.arange(len(df))
    arrs = {k: np.asarray(v, dtype=float) for k, v in colvals.items()}
    means = {k: [] for k in arrs}
    # 站→demo 的【原表位置】索引（不能用 iloc 子框的 groupby 索引，那是子框内位置）
    site_demo = {}
    for sk in np.unique(site_key):
        rows = pos[site_key == sk]
        demo_arr = demo_arr_all[rows]
        site_demo[sk] = {d: rows[demo_arr == d] for d in np.unique(demo_arr)}
    sites = list(site_demo.keys())
    for _ in range(B):
        pick_s = rng.choice(len(sites), size=len(sites), replace=True)
        idx = []
        for si in pick_s:
            w = sites[si]
            demos = list(site_demo[w].keys())
            pick_d = rng.choice(len(demos), size=len(demos), replace=True)
            for di in pick_d:
                idx.extend(site_demo[w][demos[di]])
        idx = np.asarray(idx)
        for k, v in arrs.items():
            means[k].append(v[idx].mean())
    out = {}
    for k, v in arrs.items():
        lo, hi = np.percentile(means[k], [2.5, 97.5])
        out[k] = {"mean": round(float(v.mean()), 5),
                  "se": round(float(np.std(means[k], ddof=1)), 5),
                  "ci95": [round(float(lo), 5), round(float(hi), 5)]}
    for a, b in (diffs or []):
        d = np.array(means[a]) - np.array(means[b])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[f"{a}_minus_{b}"] = {
            "mean": round(float(arrs[a].mean() - arrs[b].mean()), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)]}
    return out


def cox_slope(y, p_hat, df=None, B=500, seed=0):
    """Cox calibration slope：logit(Y) ~ a + b·logit(p̂)，b<1 即过度自信。

    IRLS 两参数 logistic；df 提供时按 website 聚类 bootstrap 给 b 的 95% 区间。
    """
    p = np.clip(np.asarray(p_hat, dtype=float), 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p))                             # logit(p̂)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])

    def irls(X, y):
        if len(y) == 0 or not 0 < y.mean() < 1 or np.ptp(X[:, 1]) < 1e-12:
            raise ValueError("Unidentifiable calibration slope")
        b = np.zeros(X.shape[1]); b[0] = math.log(y.mean() / (1 - y.mean()))
        for _ in range(50):
            eta = np.clip(X @ b, -30, 30)
            mu = 1 / (1 + np.exp(-eta)); W = mu * (1 - mu)
            H = X.T @ (X * W[:, None]); g = X.T @ (y - mu)
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
            b = b + step
            if np.max(np.abs(step)) < 1e-10:
                break
        return b

    try:
        b = irls(X, y)
    except (ValueError, np.linalg.LinAlgError):
        return {"status": "not_identifiable", "slope": None, "intercept": None}
    res = {"slope": round(float(b[1]), 4), "intercept": round(float(b[0]), 4)}
    if df is not None:
        rng = np.random.default_rng(seed)
        # 缺失 website 的行按各自 demo 成伪站（与 two_stage_boot 同口径；v1 静默丢弃）
        w_arr = df["website"].values
        na = pd.isna(w_arr) | (w_arr.astype(str) == "")
        grp = np.where(na, "_demo::" + df["demo"].values.astype(str), w_arr.astype(str))
        keys = {}
        for j, k in enumerate(grp):
            keys.setdefault(k, []).append(j)
        keys = {k: np.asarray(v) for k, v in keys.items()}
        names = list(keys.keys())
        slopes = []
        for _ in range(B):
            pick = rng.choice(len(names), size=len(names), replace=True)
            idx = np.concatenate([keys[names[i]] for i in pick])
            try:
                slopes.append(irls(X[idx], y[idx])[1])
            except (ValueError, np.linalg.LinAlgError):
                pass
        if slopes:
            lo, hi = np.percentile(slopes, [2.5, 97.5])
            res["slope_ci95_cluster"] = [round(float(lo), 4), round(float(hi), 4)]
        res["bootstrap_valid_draws"] = len(slopes)
        res["bootstrap_requested_draws"] = B
    return res


def hajek(y, w):
    """Hájek 比率估计量 Σ(y·w)/Σ(w)。"""
    y = np.asarray(y, dtype=float); w = np.asarray(w, dtype=float)
    if y.shape != w.shape or not np.isfinite(y).all() or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid Hajek values or weights")
    return float(np.sum(y * w) / np.sum(w))


def save_json(path, payload, script, params=None, overwrite=False):
    """带 freeze 头写产物（Q107/C2；Q108/P2-10 改真排他创建）。

    - 先在内存完整序列化（allow_nan=False——裸 Infinity/NaN 抛错，写入方须先
      struct_num 编码；序列化失败不产生残缺文件）；
    - 再以 `"x"` 模式**排他创建**（OS 级原子性，无检查-打开并发窗口；同名存在
      即 FileExistsError）；
    - overwrite=True 时退回 `"w"`（显式覆盖，仅限确认非冻结件）。
    路径校验（Q108/Mimosa 纵深防御）：path 须规范化后位于 outputs/ 目录内——
    现行调用链全部经 C.out_json() 拼接（无外部输入），此校验为防回归护栏。
    """
    out_root = os.path.realpath(C.OUT)
    target = os.path.realpath(path)
    if target != out_root and not target.startswith(out_root + os.sep):
        raise ValueError(f"save_json 路径越界（须位于 outputs/ 内，禁止 ../ 等）：{path}")
    if overwrite:
        raise ValueError("Overwrite is disabled for the repaired package")
    head = {"date": datetime.now().isoformat(timespec="seconds"),
            "script": script, "params": params or {}, "run": C.run_identity()}
    text = json.dumps({"freeze": head, **payload}, ensure_ascii=False, indent=1,
                      allow_nan=False)
    # Q109/Q111：打开已校验的规范化 target（而非原始 path）——缩小校验-打开间隙的
    # 攻击面（realpath 与 open 仍是两个操作，不能消除所有目录/链接替换竞争——纵深
    # 防御性质，非"消除 TOCTOU"）；二者恒指同一文件，行为不变。
    with open(target, "x", encoding="utf-8") as fh:
        fh.write(text)
    print(f"[saved] {os.path.basename(target)}")


@lru_cache(maxsize=None)
def _cost_table(split):
    return pd.read_csv(C.feature_file(f"rank_counts_{split}.csv.gz"))


def actual_costs(df, selected, split="train", unique=False):
    counts = _cost_table(split)
    aligned = df[["demo", "turn"]].merge(counts, on=["demo", "turn"], how="left", validate="one_to_one")
    prefix = "u" if unique else "b"
    matrix = aligned[[f"{prefix}{K}" for K in C.KS]].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Missing actual-cost keys")
    sel = np.asarray(selected)
    if sel.shape != (len(df),) or not np.isin(sel, range(4)).all():
        raise ValueError("Invalid tier indices")
    return matrix[np.arange(len(df)), sel.astype(int)]


def nullable_threshold(value):
    return float(value) if np.isfinite(value) else None


def rate_report(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("Rate values must be binary")
    if len(values) == 0:
        return {"n": 0, "value": None, "wilson95_descriptive": None, "status": "empty"}
    return {"n": len(values), "value": float(values.mean()),
            "wilson95_descriptive": wilson(float(values.mean()), len(values)), "status": "ok"}
