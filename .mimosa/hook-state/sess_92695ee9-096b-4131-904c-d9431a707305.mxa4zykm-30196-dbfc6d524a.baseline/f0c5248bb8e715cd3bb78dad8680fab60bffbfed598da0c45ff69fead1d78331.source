"""E2: gate operating points calibrated on CAL, then deployed unchanged."""
import numpy as np
from sklearn.metrics import roc_auc_score
import budget
import common as U
import config as C

LEVELS = [.01, .05, .10]


def np_points(g, y, levels=LEVELS, deploy_g=None, deploy_y=None):
    out = {}
    for alpha in levels:
        status, threshold = U.gate_threshold(g[y == 1], alpha)
        n = int((y == 1).sum())
        k = int(np.floor((n + 1) * alpha)) if status == "ok" else 0
        entry = {"status": status, "threshold": U.nullable_threshold(threshold),
                 "threshold_struct": U.struct_num(threshold), "nominal_alpha1": alpha,
                 "order_stat_index": k, "conditional_upper_bound": k / (n + 1) if n else None,
                 "cal_kill_given_inpool": U.rate_report(g[y == 1] < threshold),
                 "cal_false_release_given_notinpool": U.rate_report(g[y == 0] >= threshold),
                 "cal_intercept_given_notinpool": U.rate_report(g[y == 0] < threshold)}
        if deploy_g is not None:
            entry["deployed_eval"] = {
                "kill_given_inpool": U.rate_report(deploy_g[deploy_y == 1] < threshold),
                "false_release_given_notinpool": U.rate_report(deploy_g[deploy_y == 0] >= threshold),
                "intercept_given_notinpool": U.rate_report(deploy_g[deploy_y == 0] < threshold)}
        out[str(alpha)] = entry
    return out


def main():
    ctx = budget.train()
    cal, ev = ctx["cal"], ctx["ev"]
    gc = U.probability_one(ctx["gate"], cal[ctx["cols"]])
    ge = U.probability_one(ctx["gate"], ev[ctx["cols"]])
    yc, ye = cal.has_pos.to_numpy(), ev.has_pos.to_numpy()
    result = {"population": ctx["populations"],
              "auc_cal": float(roc_auc_score(yc, gc)) if len(np.unique(yc)) == 2 else None,
              "auc_eval": float(roc_auc_score(ye, ge)) if len(np.unique(ye)) == 2 else None,
              "operating_points": np_points(gc, yc, deploy_g=ge, deploy_y=ye),
              "objective": "construct thresholds at nominal kill levels; report false release and interception",
              "premises": "Fitted gate fixed and in-pool calibration/new scores jointly exchangeable. Bound is marginal over calibration and new step within the stratum; not conditional on the realized CAL sample. Premises are not established for cross-site deployment.",
              "intervals": "Wilson score descriptive intervals; dependence is not removed"}
    U.save_json(C.out_json("e2_np_gate_v2.json"), result, "e2_np_gate.py")


if __name__ == "__main__":
    main()
