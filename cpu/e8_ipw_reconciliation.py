"""E8: descriptive weighting reconciliation and failure analysis, not causal correction."""
import numpy as np
import common as U
import config as C
import propensity

CLIPS = [5., 10., 20., np.inf]


def run_arm(pi_full, pi_in, r, hp, cov50):
    y = np.where(hp == 1, 1 / np.maximum(r, 1), 0.)
    selected = cov50 == 1
    if not len(y) or not np.isfinite(pi_full).all() or not np.isfinite(pi_in).all():
        raise ValueError("Invalid weighting data")
    truth_in = float(y[hp == 1].mean()) if (hp == 1).any() else None
    truth_full = float(y.mean())
    report = {"truth_marginal_inpool_MRR": truth_in, "truth_e2e_MRR": truth_full,
              "conditional_MRR_uncorrected": float(y[selected].mean()) if selected.any() else None,
              "n": len(y), "n_inpool": int((hp == 1).sum()), "n_selected": int(selected.sum())}
    for clip in CLIPS:
        wi = np.minimum(1 / np.clip(pi_in, 1e-3, 1), clip)
        wf = np.minimum(1 / np.clip(pi_full, 1e-3, 1), clip)
        hajek = U.hajek(y[selected], wi[selected]) if selected.any() else None
        ht = float(np.mean(cov50 * y * wf))
        report[f"clip={clip}"] = {"hajek_marginal": hajek, "bias_marginal": hajek - truth_in if hajek is not None and truth_in is not None else None,
                                "ht_e2e": ht, "bias_e2e": ht - truth_full}
    # Deliberately wrong target specification remains a diagnostic arm only.
    wf = 1 / np.clip(pi_full, 1e-3, 1)
    wrong = U.hajek(y[selected], wf[selected]) if selected.any() else None
    report["full_population_propensity_hajek_diagnostic"] = {
        "value": wrong, "difference_from_full_truth": wrong - truth_full if wrong is not None else None,
        "note": "No consistency claim under the deterministic truncation mechanism"}
    return report


def main():
    tr = U.load_split("train")
    (fit, _, ev), _ = U.site_split(tr)
    models = U.fit_scorers(fit)
    specifications, diagnostic = propensity.arms(fit, ev, models)
    rows = {name: run_arm(full, conditional, ev.pos_rank.to_numpy(), ev.has_pos.to_numpy(), ev.cov50.to_numpy())
            for name, (full, conditional) in specifications.items()}
    U.save_json(C.out_json("e8_ipw_reconciliation.json"), {
        "arms": rows, "ratio_diagnostic": diagnostic,
        "scope": "Descriptive estimates versus known retrieval-rank truth in train held-out sites. S=cov50 is determined by rank outcome: MAR and positivity cannot jointly identify missing outcomes here. Clipped weighting and external prediction do not establish unbiasedness, consistency, or a causal effect. Oracle uses a different outcome and population.",
        "clips": [5, 10, 20, "inf"]}, "e8_ipw_reconciliation.py")


if __name__ == "__main__":
    main()
