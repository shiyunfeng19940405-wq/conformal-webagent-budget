"""Descriptive propensity specifications; estimates are not identification proofs."""
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import common as U
import config as C


def probability(fit, ev, columns, outcome, logistic=False):
    if fit.empty or ev.empty:
        raise ValueError("Empty propensity fit/evaluation")
    y = fit[outcome].to_numpy()
    if len(np.unique(y)) == 1:
        return np.full(len(ev), float(y[0]))
    model = LogisticRegression(max_iter=20000) if logistic else HistGradientBoostingClassifier(max_iter=400, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(fit[columns].to_numpy(), y)
    return U.probability_one(model, ev[columns].to_numpy())


def arms(fit, ev, models):
    full = U.predict_ptilde(models, ev)[:, 3]
    gate = probability(fit, ev, C.F16, "has_pos")
    raw_ratio = full / np.clip(gate, 1e-3, None)
    ratio = np.clip(raw_ratio, 1e-3, 1)
    inpool = fit[fit.has_pos == 1]
    values = {"main_ratio": (full, ratio),
              "BASE5": (probability(fit, ev, C.F5, "cov50"), probability(inpool, ev, C.F5, "cov50")),
              "gate_wrong_target": (gate, gate),
              "LogReg": (probability(fit, ev, C.F16, "cov50", True), probability(inpool, ev, C.F16, "cov50", True))}
    return values, {"n_ratio_above_one_before_clipping": int((raw_ratio > 1).sum()),
                    "n_gate_below_floor": int((gate < 1e-3).sum()),
                    "note": "estimated probability ratio, not an exact propensity identity; gate weights imply no fixed direction of Hajek bias"}
