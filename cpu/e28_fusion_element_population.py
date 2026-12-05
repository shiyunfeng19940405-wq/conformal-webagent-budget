"""E28: four approximate paired comparisons on explicitly separated populations."""
import json
import numpy as np
import pandas as pd
import budget
import common as U
import config as C
from ranking import validate_pool, rank_rr, fusion_values


def boot_draws(df, difference, B=C.BOOT_B, seed=C.BOOT_SEED):
    d = np.asarray(difference, dtype=float)
    if df.empty or d.shape != (len(df),) or not np.isfinite(d).all() or B < 2:
        raise ValueError("Invalid paired bootstrap population")
    sites = df.website.fillna("").astype(str).to_numpy()
    demos = df.demo.astype(str).to_numpy()
    site_key = np.where(sites == "", "demo:" + demos, sites)
    blocks = {}
    for site in np.unique(site_key):
        indices = np.flatnonzero(site_key == site)
        blocks[site] = {demo: indices[demos[indices] == demo] for demo in np.unique(demos[indices])}
    names, rng = list(blocks), np.random.default_rng(seed)
    draws = np.empty(B)
    for rep in range(B):
        pick = []
        for si in rng.choice(len(names), len(names), replace=True):
            ds = list(blocks[names[si]])
            for di in rng.choice(len(ds), len(ds), replace=True):
                pick.extend(blocks[names[si]][ds[di]])
        draws[rep] = d[pick].mean()
    return draws


def paired_test(df, a, b, name, population):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    draws = boot_draws(df, d)
    le, ge = float((draws <= 0).mean()), float((draws >= 0).mean())
    p = max(1 / C.BOOT_B, min(1., 2 * min(le, ge)))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"name": name, "population": population, "n": len(df), "mean_pp": float(d.mean() * 100),
            "ci95_site_demo_cluster_pp": [float(lo * 100), float(hi * 100)],
            "tail_le0": le, "tail_ge0": ge, "p_raw_bootstrap": p,
            "direction": "positive" if lo > 0 else "negative" if hi < 0 else "not_detected"}


def part_AB():
    ctx = budget.train()
    report, arrays = budget.evaluate(ctx, .10)
    mix, covmix = budget.mixture(ctx["ev"], arrays)
    name = "adaptive" if report["tau_status"] != "family_infeasible" else "Top50 reference (family infeasible)"
    return (paired_test(ctx["ev"], arrays["single"], covmix, f"1 {name} minus nominal-tier matched mixture", "train held-out sites"),
            paired_test(ctx["ev"], arrays["single"], arrays["covmat"][:, 2], f"2 {name} minus fixed K20", "train held-out sites"),
            {"budget": report, "mixture": mix})


def scored_rows(path, tag):
    with open(path, encoding="utf-8") as stream:
        records = json.load(stream)
    C.runtime.keyset(records)
    elem = U.load_elem_keys("valid")[0]
    rows, multi, mismatch = [], 0, 0
    for rec in records:
        key = (rec["demo"], int(rec["turn"]))
        if key not in elem:
            raise ValueError(f"Non-element scored step {key}")
        pool = rec["scores"]
        validate_pool(pool)
        lab = np.array([s[2] for s in pool])
        multi += int(lab.sum() > 1)
        model, ret, rank = [np.array([s[j] for s in pool]) for j in (1, 3, 4)]
        def position(values):
            order = np.argsort(-values, kind="stable")
            return int(np.flatnonzero(lab[order] == 1)[0]) + 1
        mismatch += int(position(-rank) != position(ret))
        rows.append({"demo": key[0], "turn": key[1], "rr_fusion": rank_rr(lab, fusion_values(pool)),
                     "rr_model": rank_rr(lab, model), "rr_ret": rank_rr(lab, ret)})
    if not rows:
        raise ValueError("Empty scored population")
    df = pd.DataFrame(rows)
    sites = pd.read_csv(C.feature_file("turns2_valid.csv.gz"))[["demo", "turn", "website"]]
    df = df.merge(sites, on=["demo", "turn"], validate="one_to_one")
    if len(df) != len(rows):
        raise ValueError("Missing prepared scored keys")
    return df, {"variant": tag, "n": len(df), "multi_positive_steps": multi,
                "rank_field_vs_retrieval_order_target_position_mismatch": mismatch}


def main():
    one, two, meta = part_AB()
    ten, m10 = scored_rows(C.gpu_file("valid_scores.json"), "clip10")
    family = [one, two,
              paired_test(ten, ten.rr_fusion, ten.rr_ret, "3 fusion minus retrieval", "valid covered official elements"),
              paired_test(ten, ten.rr_model, ten.rr_ret, "4 model clip10 minus retrieval", "valid covered official elements")]
    adj, reject = U.holm([item["p_raw_bootstrap"] for item in family])
    for item, p, r in zip(family, adj, reject):
        item.update(p_holm=float(p), reject_0_05=bool(r))
    U.save_json(C.out_json("e28_fusion_element_population.json"), {
        "meta": {"budget": meta, "clip10": m10, "comparison_count": len(family),
                 "scope_change": "Secondary gradient-clipping sensitivity arm retired by author before the repaired GPU run; prior development results remain disclosed and are not imported."},
        "family": family, "ranking": "MRR@50; stable row order; earliest ranked positive record; fusion .5*z(model)+.5*z(retrieval), ddof=1",
        "inference": "Approximate paired website/demo percentile bootstrap. p=2*min(tail proportions), clamped below at 1/B. Tail step 1/B, positive two-sided step 2/B; clamp is not validity proof. Holm FWER claim would require valid p values; no exact guarantee. Rejection can reflect a negative difference and does not establish superiority.",
        "family_populations": "1-2 train held-out sites; 3-4 valid covered official elements. Holm is recomputed across these four declared comparisons; old adjusted p values are not reused."}, "e28_fusion_element_population.py")


if __name__ == "__main__":
    main()
