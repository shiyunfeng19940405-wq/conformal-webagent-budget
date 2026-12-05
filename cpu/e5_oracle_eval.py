"""E5: covered-minus-uncovered Oracle RR with aligned point and interval populations."""
import json
import numpy as np
import pandas as pd
import common as U
import config as C
from ranking import pool_rr, validate_pool

K = 50


def rr_by(pool, key):
    validate_pool(pool)
    order = sorted(pool, key=lambda row: -key(row))
    return next((1 / i for i, row in enumerate(order, 1) if row[2] == 1 and i <= K), 0.0)


def rr_arm(pool, scorer):
    return pool_rr(pool, scorer)


def step_table(natural_recs, oracle_recs):
    if C.runtime.keyset(natural_recs) != C.runtime.keyset(oracle_recs):
        raise ValueError("Natural and Oracle step keys differ")
    nat = {(r["demo"], int(r["turn"])): r for r in natural_recs}
    tv = pd.read_csv(C.feature_file("turns2_valid.csv.gz"))
    wmap = {(d, int(t)): w for d, t, w in zip(tv.demo, tv.turn, tv.website)}
    elem = U.load_elem_keys("valid")[0]
    rows = []
    for o in oracle_recs:
        key = (o["demo"], int(o["turn"]))
        if key not in elem or key not in wmap:
            raise ValueError(f"Non-element or missing prepared step {key}")
        if set(o["arms"]) != {"main", "adjacent", "random"}:
            raise ValueError("Incomplete Oracle arms")
        main = o["arms"]["main"]
        for pool in o["arms"].values():
            validate_pool(pool)
            if len(pool) > 50 or sum(r[2] for r in pool) != 1:
                raise ValueError("Oracle arm requires one target record and at most 50 records")
        target_rank = min(r[4] for r in main if r[2] == 1)
        site = wmap[key]
        known = isinstance(site, str) and bool(site)
        row = {"demo": key[0], "turn": key[1], "website": site if known else f"demo:{key[0]}",
               "site_known": known, "S": int(target_rank <= K)}
        for arm in ("main", "adjacent", "random"):
            for scorer in ("model", "fusion"):
                row[f"rr_{arm}_{scorer}"] = rr_arm(o["arms"][arm], scorer)
        top = sorted(nat[key]["scores"], key=lambda r: r[4])[:K]
        same = top == main
        # Oracle puts target first; for ties that order can affect RR even with identical UID sets.
        row["natural_main_same_uid_set"] = {r[0] for r in top} == {r[0] for r in main}
        row["natural_main_same_record_order"] = same
        rows.append(row)
    if not rows:
        raise ValueError("Empty Oracle evaluation")
    return pd.DataFrame(rows)


def delta(col, df):
    a, b = df.loc[df.S == 1, col], df.loc[df.S == 0, col]
    return float(a.mean() - b.mean()) if len(a) and len(b) else None


def bootstrap_delta(df, cols, B, seed):
    blocks = {}
    for site, idx in df.groupby("website", sort=True).indices.items():
        idx = np.asarray(idx)
        demos = df.demo.to_numpy()[idx]
        blocks[site] = {d: idx[demos == d] for d in np.unique(demos)}
    rng, names = np.random.default_rng(seed), list(blocks)
    draws = {c: [] for c in cols}
    if not names:
        return draws
    for _ in range(B):
        indices = []
        for si in rng.choice(len(names), len(names), replace=True):
            ds = list(blocks[names[si]])
            for di in rng.choice(len(ds), len(ds), replace=True):
                indices.extend(blocks[names[si]][ds[di]])
        sample = df.iloc[indices]
        if sample.S.nunique() != 2:
            continue
        for col in cols:
            draws[col].append(delta(col, sample))
    return draws


def evaluate(natural_recs, oracle_recs, B=C.BOOT_B, seed=C.BOOT_SEED):
    df = step_table(natural_recs, oracle_recs)
    cols = [f"rr_{a}_{s}" for a in ("main", "adjacent", "random") for s in ("model", "fusion")]
    result = {"n": {"total": len(df), "S1": int(df.S.sum()), "S0": int((df.S == 0).sum()),
                    "known_site": int(df.site_known.sum()), "missing_site": int((~df.site_known).sum())},
              "definition": "delta=mean(RR | rank<=50)-mean(RR | rank>50), each Oracle arm fixed before sorting",
              "resampling": "paired website then demo blocks; missing site is one pseudo-site per demo",
              "protocol": "Oracle target+49 negatives; distinct from rank<=K budget policy. Stable sorting preserves each arm's record order, including target-first ties."}
    for name, subset in (("arms_full", df), ("arms_known_site", df[df.site_known])):
        draws = bootstrap_delta(subset, cols, B, seed)
        arms = {}
        for col in cols:
            d = delta(col, subset)
            a, b = subset.loc[subset.S == 1, col], subset.loc[subset.S == 0, col]
            ci = list(map(float, np.percentile(draws[col], [2.5, 97.5]))) if len(draws[col]) >= 2 else None
            arms[col] = {"delta": d, "mean_RR_S1": float(a.mean()) if len(a) else None,
                         "mean_RR_S0": float(b.mean()) if len(b) else None, "ci95_cluster": ci,
                         "bootstrap_valid_draws": len(draws[col]), "bootstrap_requested_draws": B,
                         "status": "ok" if d is not None and ci is not None else "not_estimable",
                         "direction": "positive" if ci is not None and ci[0] > 0 else "negative" if ci is not None and ci[1] < 0 else "not_detected",
                         "scope": "observed group association, not a causal intervention effect or proof of equivalence"}
        result[name] = arms
    result["natural_main_uid_set_matches"] = int(df.natural_main_same_uid_set.sum())
    result["natural_main_order_matches"] = int(df.natural_main_same_record_order.sum())
    return result


def main():
    with open(C.gpu_file("valid_scores.json"), encoding="utf-8") as stream:
        natural = json.load(stream)
    with open(C.gpu_file("e5_oracle_scores.json"), encoding="utf-8") as stream:
        oracle = json.load(stream)
    U.save_json(C.out_json("e5_oracle_v2.json"), evaluate(natural, oracle), "e5_oracle_eval.py")


if __name__ == "__main__":
    main()
