"""Strict quantile boundary on the Top-50-reachable subpopulation."""
import numpy as np
import budget
import common as U
import config as C


def strict_grid_after(q):
    if np.isnan(q):
        raise ValueError("NaN quantile")
    grid = np.round(np.arange(0, 1.0001, .001), 3)
    index = np.searchsorted(grid, q, side="right")
    return float(grid[index]) if index < len(grid) else float("inf")


def main():
    ctx = budget.train()
    cal, ev = ctx["cal"], ctx["ev"]
    mc, me = cal.cov50.to_numpy(dtype=bool), ev.cov50.to_numpy(dtype=bool)
    sc = U.nonconformity(ctx["Pcal"][mc], cal.pos_rank.to_numpy()[mc], np.ones(mc.sum()))
    Pe = U.predict_ptilde(ctx["models"], ev)[me]
    reachable = ev[me].reset_index(drop=True)
    rows = {}
    for a in (.10, .15):
        q = U.tau_orderstat(sc, a)
        tau = strict_grid_after(q)
        entry = {"q_struct": U.struct_num(q), "tau_struct": U.struct_num(tau),
                 "cal_status": "empty_no_quantile" if not len(sc) else "calibrated"}
        if reachable.empty:
            entry["eval"] = {"status": "not_evaluable", "coverage": None, "mean_records_actual": None}
        else:
            sel = U.select_K(Pe, tau)
            ranks = reachable.pos_rank.to_numpy()
            covered = ranks <= np.asarray(C.KS)[sel]
            se = U.nonconformity(Pe, ranks, np.ones(len(ranks)))
            if np.any((se <= q) & ~covered):
                raise AssertionError("Strict boundary transmission failed")
            entry["eval"] = {"status": "evaluated", "n": len(reachable), "coverage": float(covered.mean()),
                             "mean_records_actual": float(U.actual_costs(reachable, sel).mean())}
        if not len(sc):
            entry["plain_grid"] = {"status": "not_calibrable", "tau_struct": None}
        else:
            try:
                plain, _, _, status = U.tau_grid(ctx["Pcal"][mc], cal[[f"cov{K}" for K in C.KS]].to_numpy()[mc], a, with_status=True)
                entry["plain_grid"] = {"status": status, "tau_struct": U.struct_num(plain)}
            except RuntimeError:
                entry["plain_grid"] = {"status": "family_infeasible", "tau_struct": None}
        rows[str(a)] = entry
    U.save_json(C.out_json("e21_route1_strict_quantile_v2.json"),
                {"n_cal_reachable": len(sc), "per_alpha": rows,
                 "premises": "Fixed fitted model; CAL/new scores jointly exchangeable conditional on the reachable population; ranks<=50; positive strict threshold. These premises are not established by the empirical check."},
                "e21_route1_strict_quantile.py")


if __name__ == "__main__":
    main()
