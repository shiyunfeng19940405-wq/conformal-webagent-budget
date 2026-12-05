"""E10a: in-pool order-statistic gate and nonpool reference quantile."""
import numpy as np
import budget
import common as U
import config as C


def main():
    ctx = budget.train()
    cal, ev = ctx["cal"], ctx["ev"]
    gc = U.probability_one(ctx["gate"], cal[ctx["cols"]])
    ge = U.probability_one(ctx["gate"], ev[ctx["cols"]])
    hp = ev.has_pos.to_numpy(dtype=bool)
    threshold, status = ctx["gate_threshold"], ctx["gate_status"]
    gout = np.sort(gc[cal.has_pos.to_numpy() == 0])
    k0 = int(np.ceil((len(gout) + 1) * (1 - C.BETA_RELEASE)))
    c0 = float(gout[min(k0, len(gout)) - 1]) if len(gout) else None
    killed = ge < threshold
    n1 = int((cal.has_pos == 1).sum())
    k1 = int(np.floor((n1 + 1) * C.ALPHA1)) if status == "ok" else 0
    per_site = {}
    for site, indices in ev.groupby("website").indices.items():
        indices = np.asarray(indices)
        if hp[indices].sum() >= 30:
            per_site[str(site)] = U.rate_report(killed[indices][hp[indices]])
    U.save_json(C.out_json("e10a_mondrian_gate_cert_v2.json"), {
        "population": ctx["populations"], "gate_status": status,
        "constructs": {"inpool": {"n_cal": n1, "c1": U.nullable_threshold(threshold), "c1_struct": U.struct_num(threshold),
                                  "nominal_alpha1": C.ALPHA1, "order_stat_index": k1,
                                  "conditional_upper_bound": k1 / (n1 + 1) if n1 else None},
                       "notinpool": {"n_cal": len(gout), "c0_reference": c0,
                                     "role": "reference quantile only; not deployed; no beta risk guarantee"}},
        "eval": {"kill_given_inpool": U.rate_report(killed[hp]),
                 "false_release_given_notinpool": U.rate_report(~killed[~hp]),
                 "E1_given_inpool": U.rate_report((killed & (ev.pos_rank.to_numpy() > 5))[hp])},
        "per_site_inpool_n_at_least_30": per_site,
        "premises": "Fixed fitted gate and jointly exchangeable in-pool calibration/new scores. Conditional refers to the stratum; the bound is marginal over CAL and new step, not conditional on realized CAL. No established deployment certificate."}, "e10a_mondrian_gate_cert.py")


if __name__ == "__main__":
    main()
