"""Shared v3.6 budget evaluation, with exact record and UID costs."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import common as U
import config as C


def train(cols=None, seed=C.SPLIT_SEED):
    cols = list(C.F16 if cols is None else cols)
    table = U.load_split("train")
    (fit, cal, ev), sites = U.site_split(table, seed=seed)
    if min(len(fit), len(cal), len(ev)) == 0:
        raise ValueError("FIT, CAL and EVAL must all be nonempty")
    models = U.fit_scorers(fit, feats=cols)
    gate = HistGradientBoostingClassifier(max_iter=400, random_state=0).fit(fit[cols], fit.has_pos)
    gcal = U.probability_one(gate, cal[cols])
    status, threshold = U.gate_threshold(gcal[cal.has_pos.to_numpy() == 1], C.ALPHA1)
    return {"fit": fit, "cal": cal, "ev": ev, "cols": cols, "models": models, "gate": gate,
            "Pcal": U.predict_ptilde(models, cal, feats=cols),
            "gate_status": status, "gate_threshold": threshold,
            "populations": {"available_element_steps": len(table), "fit": len(fit), "cal": len(cal),
                            "eval": len(ev), "excluded_missing_site": len(table) - len(fit) - len(cal) - len(ev),
                            "sites": [len(s) for s in sites]}}


def calibrated(context, alpha):
    labels = context["cal"][[f"cov{K}" for K in C.KS]].to_numpy(dtype=int)
    try:
        return U.tau_grid(context["Pcal"], labels, alpha=alpha, with_status=True)
    except RuntimeError:
        return float("inf"), U.crc_level(len(labels), alpha), float(labels[:, 3].mean()), "family_infeasible"


def mean_or_none(values):
    values = np.asarray(values)
    return float(values.mean()) if len(values) else None


def evaluate(context, alpha, df=None, split="train"):
    df = context["ev"] if df is None else df
    if df.empty:
        return {"status": "not_evaluable", "n": 0}, None
    tau, level, cal_cov, status = calibrated(context, alpha)
    P = U.predict_ptilde(context["models"], df, feats=context["cols"])
    sel = U.select_K(P, tau)
    killed = U.probability_one(context["gate"], df[context["cols"]]) < context["gate_threshold"]
    hp = df.has_pos.to_numpy(dtype=bool)
    ranks = df.pos_rank.to_numpy()
    covmat = df[[f"cov{K}" for K in C.KS]].to_numpy(dtype=bool)
    single = covmat[np.arange(len(df)), sel]
    sel_two = np.where(killed, 0, sel)
    two = covmat[np.arange(len(df)), sel_two]
    expected = hp & (ranks > 0) & (ranks <= np.asarray(C.KS)[sel])
    if not np.array_equal(single, expected) or np.any(two & ~single):
        raise AssertionError("Coverage event reconciliation failed")
    E1 = hp & killed & (ranks > C.KS[0])
    E2 = hp & ~killed & ~single
    if not np.array_equal(E1 | E2, hp & ~two):
        raise AssertionError("Two-stage error decomposition failed")
    physical = hp & (ranks > C.K_MAX)
    gate_extra = hp & killed & (ranks > C.KS[0]) & (ranks <= C.K_MAX)
    budget_extra = hp & ~killed & (ranks <= C.K_MAX) & ~single
    if not np.array_equal(physical | gate_extra | budget_extra, hp & ~two):
        raise AssertionError("Physical/extra-gate/extra-budget ledger failed")
    p = float(hp.mean())

    def report(indices, coverage):
        b = U.actual_costs(df, indices, split=split)
        u = U.actual_costs(df, indices, split=split, unique=True)
        nominal = np.asarray(C.KS)[indices]
        return {"coverage_full": float(coverage.mean()), "n": len(df),
                "denominator": "all available official element steps in this evaluation population",
                "coverage_inpool": mean_or_none(coverage[hp]), "n_inpool": int(hp.sum()),
                "wilson95_descriptive": U.wilson(float(coverage.mean()), len(df)),
                "mean_records_actual": float(b.mean()), "mean_unique_uids": float(u.mean()),
                "mean_min_approx": float(np.minimum(nominal, df.n_cand).mean()),
                "mean_nominal_tier": float(nominal.mean()),
                "tier_distribution": {str(K): float((nominal == K).mean()) for K in C.KS}}

    result = {"alpha2": alpha, "tau_status": status, "tau_struct": U.struct_num(tau),
              "policy_role": "Top50 reference, calibration infeasible" if status == "family_infeasible" else "empirically calibrated budget policy",
              "tau": U.nullable_threshold(tau), "cal_level": level, "cal_coverage": cal_cov,
              "single": report(sel, single), "two_stage": report(sel_two, two),
              "gate": {"status": context["gate_status"], "threshold_struct": U.struct_num(context["gate_threshold"]),
                       "killed_inpool": int((hp & killed).sum()), "inpool": int(hp.sum()),
                       "kill_rate_inpool": mean_or_none(killed[hp])},
              "joint": {"P_E1_inpool": mean_or_none(E1[hp]), "P_E2_inpool": mean_or_none(E2[hp]),
                        "P_union_inpool": mean_or_none((E1 | E2)[hp]),
                        "disjoint_ledger_inpool": {"physical_rank_gt50": mean_or_none(physical[hp]),
                                                  "gate_extra_on_reachable": mean_or_none(gate_extra[hp]),
                                                  "budget_extra_on_released_reachable": mean_or_none(budget_extra[hp])},
                        "E1_note": "E1 is a risk bookkeeping event, including killed rank>50 cases; it is neither all gate kills nor solely incremental loss on reachable cases",
                        "conditional_effective_nominal": C.ALPHA1 + alpha / p if p else None,
                        "conditional_algebra_reference_A": p * (1 - C.ALPHA1) - alpha,
                        "reference_note": "Requires both relevant risk upper bounds; not an established guarantee for this implementation"}}
    if status != "family_infeasible" and cal_cov < level:
        raise AssertionError("CAL constraint not satisfied")
    arrays = {"P": P, "sel": sel, "sel_two": sel_two, "single": single, "two": two,
              "killed": killed, "hp": hp, "covmat": covmat}
    return result, arrays


def mixture(df, arrays):
    nominal = np.asarray(C.KS)[arrays["sel"]]
    q = float((nominal.mean() - 5) / 45)
    sel = np.where(np.random.default_rng(0).random(len(df)) < q, 3, 0)
    coverage = arrays["covmat"][np.arange(len(df)), sel].astype(float)
    cost = U.actual_costs(df, sel)
    expected_cost = q * U.actual_costs(df, np.full(len(df), 3)) + (1 - q) * U.actual_costs(df, np.zeros(len(df), dtype=int))
    return {"q_top50": q, "matching": "nominal tier budget; actual costs are reported separately",
            "coverage_full": float(coverage.mean()), "mean_records_actual": float(cost.mean()),
            "expected_mean_records_actual": float(expected_cost.mean())}, coverage
