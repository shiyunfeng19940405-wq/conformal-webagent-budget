"""E22: correct conditional AIPW algebra, with the same identification limits as E8."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import common as U
import config as C
import propensity

CLIPS = [5., 10., 20., np.inf]


def main():
    tr = U.load_split("train")
    (fit, _, ev), _ = U.site_split(tr)
    models = U.fit_scorers(fit)
    probabilities, diagnostic = propensity.arms(fit, ev, models)
    observed = fit[fit.cov50 == 1]
    if observed.empty:
        raise ValueError("No observed FIT outcomes for AIPW regression")
    fitted_outcomes = {}
    yf = 1 / observed.pos_rank.to_numpy()
    for tag, cols in (("F16", C.F16), ("BASE5", C.F5)):
        m = HistGradientBoostingRegressor(max_iter=400, random_state=0).fit(observed[cols].to_numpy(), yf)
        fitted_outcomes[tag] = m.predict(ev[cols].to_numpy())
    hp, S, r = ev.has_pos.to_numpy(), ev.cov50.to_numpy(), ev.pos_rank.to_numpy()
    y = np.where(hp == 1, 1 / np.maximum(r, 1), 0.)
    truth = float(y.mean())
    rows = {}
    for arm, (_, pi) in probabilities.items():
        for model, prediction in fitted_outcomes.items():
            if not np.isfinite(prediction).all():
                raise ValueError("Nonfinite AIPW outcome prediction")
            entry = {}
            for clip in CLIPS:
                weight = np.minimum(1 / np.clip(pi, 1e-3, 1), clip)
                estimate = float(np.mean(hp * (prediction + S * weight * (y - prediction))))
                entry[f"clip={clip}"] = {"aipw_e2e": estimate, "difference_from_truth": estimate - truth}
            rows[f"{arm}_{model}"] = entry
    U.save_json(C.out_json("e22_aipw_corrected.json"), {
        "truth_e2e": truth, "arms": rows, "ratio_diagnostic": diagnostic,
        "formula": "mean[H*{m_hat + S*clip(1/pi_in)*(Y-m_hat)}]",
        "scope": "Correct algebra does not restore MAR/positivity under outcome-determined selection. Descriptive failure analysis; estimates may lie outside [0,1]. No double-robust identification guarantee."}, "e22_aipw_corrected.py")


if __name__ == "__main__":
    main()
