"""E11: new-run curves with actual record costs and conditional algebra references."""
import json
import numpy as np
import pandas as pd
import common as U
import config as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    per = pd.read_csv(C.input_json("e4_policy_eval_v2.csv.gz"))
    if per.empty:
        raise ValueError("Empty E4 evaluation")
    P = per[["p5", "p10", "p20", "p50"]].to_numpy()
    covmat = per[[f"cov{K}" for K in C.KS]].to_numpy()
    hp = per.has_pos.to_numpy(dtype=bool)
    if not hp.any():
        raise ValueError("No in-pool steps for the conditional panel")
    costs = np.column_stack([U.actual_costs(per, np.full(len(per), j)) for j in range(4)])
    def point(sel):
        cov = covmat[np.arange(len(per)), sel]
        return [float(costs[np.arange(len(per)), sel].mean()), float(cov.mean()), float(cov[hp].mean())]
    fixed = [point(np.full(len(per), j)) for j in range(4)]
    mix = []
    for q in np.linspace(0, 1, 21):
        cov = q * covmat[:, 3] + (1 - q) * covmat[:, 0]
        mix.append([float((q * costs[:, 3] + (1 - q) * costs[:, 0]).mean()), float(cov.mean()), float(cov[hp].mean())])
    adaptive = [point(U.select_K(P, float(t))) for t in np.append(np.round(np.arange(0, 1.0001, .01), 2), np.inf)]
    adaptive.sort(key=lambda p: p[0])
    with open(C.input_json("e9a_joint_bound_v2.json"), encoding="utf-8") as stream:
        algebra = json.load(stream)
    refs = algebra["conversion_situationA"]
    ceiling = float(covmat[:, 3].mean())
    fig, axes = plt.subplots(2, 1, figsize=(9, 10), sharex=True, layout="constrained")
    for ax, column in zip(axes, (2, 1)):
        for name, values, style in (("Fixed K", fixed, "o-"), ("Mixture (expected)", mix, ":"), ("Adaptive threshold sweep", adaptive, "-")):
            ax.plot([p[0] for p in values], [p[column] for p in values], style, label=name)
        ax.grid(alpha=.25)
    axes[0].axhline(.9, color="#3972b4", ls="--", label="Nominal reference 0.90 (not a certificate)")
    for a, field, color in ((.10, "alpha2_0.10", "#3972b4"), (.15, "alpha2_0.15", "#905fa5")):
        axes[1].axhline(refs[field], color=color, ls="--", label=f"Conditional algebra A, alpha2={a}: {refs[field]:.4f}")
    axes[1].axhline(ceiling, color="#3d875e", ls="-.", label=f"Top50 reachable ceiling: {ceiling:.4f}")
    axes[0].set_ylabel("Coverage conditional on target in pool")
    axes[1].set_ylabel(f"Full-population coverage (EVAL n={len(per)})")
    axes[1].set_xlabel("Actual mean candidate-record count")
    axes[0].set_title("Repaired-run budget and coverage")
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
    fig.savefig(C.out_json("e11_dual_panel_repaired.png"), dpi=200)
    plt.close(fig)
    U.save_json(C.out_json("e11_dual_panel_repaired.json"), {
        "fixed": fixed, "mixture_expected": mix, "adaptive_exploratory_sweep": adaptive,
        "references": refs, "ceiling": ceiling,
        "protocol": "rank<=K records; duplicates and rank-tie overflow included. UID set size is separate.",
        "note": "Exploratory sweep is not evidence of optimum selection on independent data. Conditional algebra requires risk premises not established here. Oracle and scene-adapted comparator are evaluated separately, not plotted."}, "e11_dual_panel_figure.py")


if __name__ == "__main__":
    main()
