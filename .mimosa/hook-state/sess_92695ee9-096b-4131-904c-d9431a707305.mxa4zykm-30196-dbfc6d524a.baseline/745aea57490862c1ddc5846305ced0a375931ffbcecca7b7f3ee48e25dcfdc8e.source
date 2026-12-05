"""Scene-adapted two-stage calibration comparison; no inheritance of the paper theorem."""
import math
import numpy as np
import budget
import common as U
import config as C

TAU_GRID = np.append(np.round(np.arange(0, 1.0001, .001), 3), np.inf)


def crc_bound(n, alpha):
    U.validate_alpha(alpha)
    return n - math.ceil((n + 1) * (1 - alpha))


def eval_policy(killed, sel, covmat, ranks, hp, unused):
    sel2 = np.where(killed, 0, sel)
    cov = covmat[np.arange(len(ranks)), sel2].astype(bool)
    E1 = hp & killed & (ranks > 5)
    E2 = hp & ~killed & ~cov
    return cov, np.asarray(C.KS)[sel2], E1, E2


def their_arm(g_cal, Pcal, covcal, cal, beta, with_L1=True, constraint="paper"):
    """论文口径联合校准 (θ, τ)，最小化平均送出量。

    constraint="paper"（主臂，论文定理 1/3 口径）：L₁≤α₁ 且 L₂(=在池联合漏检)≤α₂，
        α₂=β−α₁——两风险分别受控，总预算 β 与本文臂相同；
    constraint="joint_budget"（v1 实现的放宽版，论文无此口径）：L₁≤α₁ 且 联合≤β=α₁+α₂，
        因 L₂=union ⊇ E₂，同一总预算下联合约束严格弱于分别约束，保留作敏感性。"""
    a2 = round(beta - C.ALPHA1, 2)
    hpc = cal.has_pos.values.astype(bool)
    r = cal.pos_rank.values
    costs = np.column_stack([U.actual_costs(cal, np.full(len(cal), j)) for j in range(4)])
    n_in = int(hpc.sum())
    B2 = crc_bound(n_in, beta if constraint == "joint_budget" else a2)
    B1 = crc_bound(n_in, C.ALPHA1)
    s = U.nonconformity(Pcal, r, cal.has_pos.values)          # τ ≤ s ⇒ 该 turn 漏检（5<r≤50）
    mid = hpc & (r > 5) & (r <= 50)                            # 内层计数集合（r≤5 永不漏）
    out50 = hpc & (r > 50)                                     # 放行也漏（档位外）

    def infeasible(reason):
        return {"infeasible": True, "reason": reason, "constraint": constraint,
                "beta": beta, "alpha2": a2, "n_cal_inpool": n_in,
                "bound_L1": B1, "bound_L2": B2,
                "note": "论文口径下 CAL 不可行：无需兜底直接如实报告（对照结论按不可行档读）"}

    # ---- 步骤1：θ* = 放行集最大（K=50）时满足联合风险的最大 θ ----
    # 联合计数(θ, τ→∞) = E1c(θ) + base(θ)；E1c 非降、base 非增 ⇒ 先算各断点
    cand = np.unique(g_cal)                                    # 精确断点（升序）
    e1c = np.array([int((hpc & (g_cal < t) & (r > 5)).sum()) for t in cand])
    base = np.array([int((hpc & (g_cal >= t) & (r > 50)).sum()) for t in cand])
    feas = e1c + base <= B2
    theta_star = float(cand[feas][-1]) if feas.any() else None
    l1ok = e1c <= B1
    theta_L1 = float(cand[l1ok][-1]) if l1ok.any() else None
    if theta_star is None:
        return infeasible("step1_no_theta_feasible")
    if with_L1 and theta_L1 is None:
        return infeasible("step1_no_theta_L1_feasible")
    start = min(theta_star, theta_L1) if with_L1 else theta_star

    # ---- 步骤2：自 start 向下扫断点；内层 = 满足联合约束的最小网格 τ ----
    order = cand[::-1]
    best = None
    mono_cnt_ok = True
    for t in order:
        if t > start + 1e-12:
            continue
        kill = g_cal < t
        e1_t = int((hpc & kill & (r > 5)).sum())
        base_t = int((hpc & ~kill & out50).sum())
        cap = B2 - e1_t - base_t
        if cap < 0:
            continue
        s_rel = np.sort(s[mid & ~kill])                        # 放行且可漏检者的分数
        cnt = len(s_rel) - np.searchsorted(s_rel, TAU_GRID, side="left")   # #{s ≥ τ}
        if not np.all(np.diff(cnt) <= 0):
            mono_cnt_ok = False
        ok = np.where(cnt <= cap)[0]
        if len(ok) == 0:
            continue
        tau_t = float(TAU_GRID[ok[0]])
        sel = U.select_K(Pcal, tau_t)
        size = costs[np.arange(len(cal)), np.where(kill, 0, sel)]
        cost = float(size.mean())
        if best is None or cost < best["cost"] - 1e-12:        # 严格更优才换（并列取更省杀的高 θ）
            best = {"cost": cost, "theta": float(t), "tau": tau_t,
                    "e1c": e1_t, "base": base_t, "cap": int(cap)}
    if best is None:
        return infeasible("step2_no_feasible_pair")
    assert mono_cnt_ok, "内层计数关于 τ 的单调性破坏（公式错误）"

    # ---- 慢路径交叉检查：快路径联合计数必须等于直接评价的 E₁∪E₂ ----
    kill = g_cal < best["theta"]
    sel = U.select_K(Pcal, best["tau"])
    _, _, Ec1, Ec2 = eval_policy(kill, sel, covcal, r, hpc, np.asarray(C.KS)[sel])
    joint_direct = int((Ec1 | Ec2)[hpc].sum())
    s_rel = np.sort(s[mid & ~kill])
    joint_fast = best["e1c"] + best["base"] + int((s_rel >= best["tau"]).sum())
    assert joint_direct == joint_fast, f"快慢路径不一致: {joint_direct} vs {joint_fast}"
    assert joint_fast <= B2, "第二段 CAL 约束被违反"
    assert (not with_L1) or best["e1c"] <= B1, "L₁ CAL 约束被违反"

    return {"infeasible": False, "constraint": constraint, "beta": beta, "alpha2": a2,
            "theta": best["theta"], "tau": best["tau"], "n_cal_inpool": n_in,
            "bound_L2": B2, "bound_L1": B1, "with_L1": with_L1,
            "cal_joint_count": joint_fast, "cal_union_rate": round(joint_fast / n_in, 4),
            "cal_mean_size": best["cost"]}



def evaluate_pair(ctx, theta, tau):
    ev = ctx["ev"]
    P = U.predict_ptilde(ctx["models"], ev, feats=ctx["cols"])
    g = U.probability_one(ctx["gate"], ev[ctx["cols"]])
    sel = U.select_K(P, tau)
    killed = g < theta
    hp = ev.has_pos.to_numpy(dtype=bool)
    cov, _, E1, E2 = eval_policy(killed, sel, ev[[f"cov{K}" for K in C.KS]].to_numpy(),
                                ev.pos_rank.to_numpy(), hp, None)
    size = U.actual_costs(ev, np.where(killed, 0, sel))
    return {"coverage_full": float(cov.mean()), "mean_records_actual": float(size.mean()),
            "union_inpool": float((E1 | E2)[hp].mean()) if hp.any() else None}, cov, size


def threshold_payload(policy):
    out = dict(policy)
    for field in ("theta", "tau"):
        if field in out:
            out[field + "_struct"] = U.struct_num(out[field])
            out[field] = U.nullable_threshold(out[field])
    return out


def main():
    ctx = budget.train()
    cal, ev = ctx["cal"], ctx["ev"]
    gcal = U.probability_one(ctx["gate"], cal[ctx["cols"]])
    covcal = cal[[f"cov{K}" for K in C.KS]].to_numpy()
    result = {}
    for beta in (.10, .15, .20):
        alpha2 = round(beta - C.ALPHA1, 2)
        ours, arrays = budget.evaluate(ctx, alpha2)
        entry = {"ours": ours, "comparators": {}}
        for tag, with_l1, constraint in (("separate", True, "paper"),
                                         ("relaxed_joint_budget", True, "joint_budget"),
                                         ("relaxed_without_L1", False, "joint_budget")):
            policy = their_arm(gcal, ctx["Pcal"], covcal, cal, beta, with_l1, constraint)
            report = threshold_payload(policy)
            if not policy["infeasible"]:
                measured, cov, cost = evaluate_pair(ctx, policy["theta"], policy["tau"])
                boot = U.two_stage_boot(ev, {"coverage_difference": arrays["two"].astype(float) - cov,
                                             "cost_difference": U.actual_costs(ev, arrays["sel_two"]) - cost})
                report.update({"eval": measured, "ours_minus_comparator": boot})
            entry["comparators"][tag] = report
        result[str(beta)] = entry
    U.save_json(C.out_json("e9d_ijcai_comparison.json"),
                {"per_beta": result, "cost": "actual rank<=K record count",
                 "fidelity": "Scene-adapted 0/1 risk mapping and feasible-set cost minimization; risk objects differ from the source paper. No claim of theorem inheritance.",
                 "precision": "Full precision for calibration, deployment, and bootstrap; threshold display never controls decisions"},
                "e9d_ijcai_comparison.py")


if __name__ == "__main__":
    main()
