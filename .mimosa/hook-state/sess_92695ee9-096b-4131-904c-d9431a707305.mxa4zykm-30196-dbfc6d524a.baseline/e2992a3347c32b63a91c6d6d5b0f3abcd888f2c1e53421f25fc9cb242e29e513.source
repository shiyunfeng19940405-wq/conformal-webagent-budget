"""Full-CAL grid calibration and per-step repaired evaluation."""
import numpy as np
import budget
import common as U
import config as C


def main():
    ctx = budget.train()
    result, arrays = budget.evaluate(ctx, C.ALPHA2)
    cal, ev = ctx["cal"], ctx["ev"]
    mc = cal.cov50.to_numpy(dtype=bool)
    s = U.nonconformity(ctx["Pcal"][mc], cal.pos_rank.to_numpy()[mc], np.ones(mc.sum()))
    q = U.tau_orderstat(s)
    try:
        ts, _, _, sub_status = U.tau_grid(ctx["Pcal"][mc], cal[[f"cov{K}" for K in C.KS]].to_numpy()[mc], with_status=True)
    except RuntimeError:
        ts, sub_status = float("inf"), "not_calibrable_or_infeasible"
    gap = abs(ts - q) if np.isfinite(ts) and np.isfinite(q) else None
    if gap is not None and gap > .001 + 1e-12:
        raise AssertionError("Reachable-subpopulation grid/quantile check failed")
    if ts > 0 and mc.any():
        sc = U.select_K(ctx["Pcal"][mc], ts)
        observed = cal[[f"cov{K}" for K in C.KS]].to_numpy()[mc][np.arange(mc.sum()), sc].astype(bool)
        if not np.array_equal(observed, s < ts):
            raise AssertionError("Lemma event identity failed in its admissible population")
    sel = arrays["sel"]
    per = ev[["website", "demo", "turn", "has_pos", "pos_rank", "n_cand", "cov1", "cov5", "cov10", "cov20", "cov50"]].copy()
    for j, K in enumerate(C.KS):
        per[f"p{K}"] = arrays["P"][:, j]
    per["K_star"] = np.asarray(C.KS)[sel]
    per["covered"] = arrays["single"].astype(int)
    per["set_size_eff"] = U.actual_costs(ev, sel)
    per["set_size_unique_uid"] = U.actual_costs(ev, sel, unique=True)
    per["set_size_min_approx"] = np.minimum(per.K_star, per.n_cand)
    per["s_inpool"] = U.nonconformity(arrays["P"], ev.pos_rank.to_numpy(), ev.has_pos.to_numpy())
    per.to_csv(C.out_json("e4_policy_eval_v2.csv.gz"), index=False, compression="gzip")
    U.save_json(C.out_json("e4_conformal_set_v2.json"),
                {"populations": ctx["populations"], "policy": result,
                 "lemma_diagnostic": {"population": "CAL cov50=1", "grid_tau": U.struct_num(ts),
                                      "orderstat": U.struct_num(q), "status": sub_status, "gap": gap},
                 "identity_note": "Full-CAL policy coverage is calibrated empirically in CRC form; subpopulation quantile check does not establish a full-CAL theorem"},
                "e4_conformal_set_tau.py")


if __name__ == "__main__":
    main()
