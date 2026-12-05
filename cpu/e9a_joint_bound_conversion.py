"""Two-stage error ledger and conditional algebra reference, without certificate claims."""
import numpy as np
import pandas as pd
import budget
import common as U
import config as C


def main():
    ctx = budget.train()
    result, arrays = budget.evaluate(ctx, C.ALPHA2)
    ev = ctx["ev"]
    per = pd.read_csv(C.input_json("e4_policy_eval_v2.csv.gz"))
    if list(zip(per.demo, per.turn)) != list(zip(ev.demo, ev.turn)):
        raise AssertionError("E4 step identity/order mismatch")
    if not np.array_equal(per.covered.to_numpy(dtype=bool), arrays["single"]):
        raise AssertionError("E4 repaired coverage reproduction failed")
    hp = arrays["hp"]
    p = float(hp.mean())
    boot = U.two_stage_boot(ev, {"inpool": hp.astype(float)})
    conversions = {"formula": "p*(1-alpha1)-alpha2",
                   "alpha2_0.10": p * (1 - C.ALPHA1) - .10,
                   "alpha2_0.15": p * (1 - C.ALPHA1) - .15,
                   "alpha2_bootLB": boot["inpool"]["ci95"][0] * (1 - C.ALPHA1) - C.ALPHA2,
                   "note": "Conditional algebra requiring relevant risk bounds; a reference, not an established guarantee"}
    U.save_json(C.out_json("e9a_joint_bound_v2.json"),
                {"populations": ctx["populations"], "two_stage": result, "P_inpool_eval": p,
                 "ceiling_full": float(ev.cov50.mean()), "conversion_situationA": conversions},
                "e9a_joint_bound_conversion.py")


if __name__ == "__main__":
    main()
