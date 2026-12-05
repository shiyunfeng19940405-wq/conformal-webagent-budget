"""Appendix-only threshold feedback heuristic; no ACI theorem inheritance."""
import numpy as np
import pandas as pd
import common as U
import config as C


def main():
    table = pd.read_csv(C.input_json("e4_policy_eval_v2.csv.gz"))
    profiles = table.groupby("website").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                             actual_cost=("set_size_eff", "mean")).reset_index()
    traces = []
    for site, group in table.groupby("website", sort=True):
        group = group.sort_values(["demo", "turn"], kind="stable")
        P = group[["p5", "p10", "p20", "p50"]].to_numpy()
        cov = group[[f"cov{K}" for K in C.KS]].to_numpy()
        tau = .5
        covered = []
        for i in range(len(group)):
            sel = U.select_K(P[i:i+1], tau)[0]
            value = bool(cov[i, sel])
            covered.append(value)
            tau = float(np.clip(tau + .01 * (int(not value) - C.ALPHA2), 0, 1))
        traces.append({"website": site, "n": len(group), "mean_coverage": float(np.mean(covered)), "final_tau": tau})
    U.save_json(C.out_json("e20_threshold_feedback_heuristic.json"),
                {"station_profiles": profiles.to_dict("records"), "heuristic": traces,
                 "role": "appendix exploration on fixed corpus order; direct score-threshold updates, not Gibbs-Candes ACI"},
                "e20_station_aci_preview.py")


if __name__ == "__main__":
    main()
