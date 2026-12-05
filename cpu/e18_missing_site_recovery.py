"""E18: missing-site sensitivity from structured navigation metadata only."""
from collections import Counter
import pandas as pd
import budget
import common as U
import config as C
from data import replay
from data.prepare_inputs import website


def recover_site(demo, official):
    events, path = replay.events(C.BASE, demo)
    if events is None:
        return None, {"status": "missing_replay"}
    hosts = [website(h) for h in replay.navigation_hosts(events)]
    if not hosts:
        return None, {"status": "no_navigation_metadata"}
    counts = Counter(hosts)
    top, n = counts.most_common(1)[0]
    tied = sum(v == n for v in counts.values()) > 1
    accepted = not tied and n / len(hosts) >= .60
    return (top if accepted else None), {"status": "recovered" if accepted else "ambiguous",
                   "evidence": "action.arguments.metadata.url and explicit navigation URL",
                   "votes": dict(counts), "share": n / len(hosts), "is_known_site": top in official,
                   "replay_sha256": C.runtime.sha256(path)}


def profile(df):
    return {"n": len(df), "demos": int(df.demo.nunique()),
            "inpool": U.rate_report(df.has_pos.to_numpy()), "cov50": U.rate_report(df.cov50.to_numpy())}


def main():
    tr = U.load_split("train")
    mask = tr.website.isna() | (tr.website.astype(str) == "")
    missing, known = tr[mask].copy(), tr[~mask].copy()
    sites = set(known.website.unique())
    mapping, recovered = [], {}
    for demo, group in missing.groupby("demo"):
        site, evidence = recover_site(demo, sites)
        recovered[demo] = site
        mapping.append({"demo": demo, "n_steps": len(group), "site_recovered": site, **evidence})
    pd.DataFrame(mapping, columns=["demo", "n_steps", "site_recovered", "status", "evidence", "votes", "share", "is_known_site", "replay_sha256"]).to_csv(C.out_json("missing_site_mapping.csv"), index=False, encoding="utf-8-sig")
    ctx = budget.train()
    reports = {str(alpha): budget.evaluate(ctx, alpha, df=missing)[0] for alpha in (.10, .15)}
    completed = tr.copy()
    completed.loc[mask, "website"] = [recovered.get(d) for d in completed.loc[mask, "demo"]]
    (fit, cal, ev), parts = U.site_split(completed)
    if min(len(fit), len(cal), len(ev)) == 0:
        sensitivity = {"status": "empty_partition"}
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        gate = HistGradientBoostingClassifier(max_iter=400, random_state=0).fit(fit[C.F16], fit.has_pos)
        gs = U.probability_one(gate, cal[C.F16])
        status, threshold = U.gate_threshold(gs[cal.has_pos.to_numpy() == 1], C.ALPHA1)
        models = U.fit_scorers(fit)
        altered = {"fit": fit, "cal": cal, "ev": ev, "cols": C.F16, "models": models, "gate": gate,
                   "Pcal": U.predict_ptilde(models, cal), "gate_status": status, "gate_threshold": threshold}
        sensitivity = {"n_sites": [len(s) for s in parts], "n_steps": [len(fit), len(cal), len(ev)],
                       "reports": {str(a): budget.evaluate(altered, a)[0] for a in (.10, .15)}}
    U.save_json(C.out_json("e18_missing_site_recovery.json"), {
        "profiles": {"known_site": profile(known), "missing_site": profile(missing)},
        "mapping": mapping, "same_repaired_policy_on_missing": reports,
        "completed_site_resplit_sensitivity": sensitivity,
        "reference_repaired_known_site": {str(a): budget.evaluate(ctx, a)[0] for a in (.10, .15)},
        "scope": "Appendix sensitivity; structured URLs only. Majority-based demo affiliation is a heuristic; multi-site and unresolved demos are disclosed."}, "e18_missing_site_recovery.py")


if __name__ == "__main__":
    main()
