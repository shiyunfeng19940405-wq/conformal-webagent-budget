"""Fixed-corpus repeated site splits; provenance-bound checkpoint and strict prefix check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import common as U
import config as C
import runtime

ALPHAS = [0.05, 0.10, 0.15, 0.20]


def expected_seed(rep):
    return C.SPLIT_SEED if rep == 0 else 1000 + rep


def one_repeat(table, seed):
    (fit, cal, ev), _ = U.site_split(table, seed=seed)
    if min(len(fit), len(cal), len(ev)) == 0:
        raise ValueError("Empty site-split partition")
    models = U.fit_scorers(fit)
    pc, pe = U.predict_ptilde(models, cal), U.predict_ptilde(models, ev)
    cc, ce = (d[[f"cov{K}" for K in C.KS]].to_numpy(dtype=int) for d in (cal, ev))
    row = {"seed": seed, "n_eval": len(ev), "ceiling": float(ce[:, 3].mean())}
    for alpha in ALPHAS:
        try:
            tau, level, calcov, status = U.tau_grid(pc, cc, alpha, with_status=True)
        except RuntimeError:
            tau, level, calcov, status = float("inf"), U.crc_level(len(cal), alpha), float(cc[:, 3].mean()), "family_infeasible"
        sel = U.select_K(pe, tau)
        row[f"a{alpha}"] = {"tau": U.struct_num(tau), "status": status, "cal_level": level,
                            "cal_coverage": calcov, "coverage": float(ce[np.arange(len(ev)), sel].mean()),
                            "mean_records_actual": float(U.actual_costs(ev, sel).mean())}
    return row


def assert_same(a, b):
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise AssertionError("Prefix fields differ")
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, float):
        if not np.isclose(a, b, rtol=0, atol=1e-12):
            raise AssertionError((a, b))
    elif a != b:
        raise AssertionError((a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--prefix-check", type=int)
    args = parser.parse_args()
    if args.prefix_check is None:
        args.prefix_check = min(3, args.repeats)
    if args.repeats < 2 or not 1 <= args.prefix_check <= args.repeats:
        raise ValueError("Invalid repeat/prefix count")
    table = U.load_split("train")
    source_dir = Path(__file__).parent
    source_hashes = {p.name: runtime.sha256(p) for p in sorted(source_dir.glob("*.py"))}
    identity = {"prepared": runtime.sha256(C.FEATURE_DIR / "COMPLETE.json"), "sources": source_hashes,
                "alphas": ALPHAS, "seed_rule": "seed0 then 1000+rep", "repeats": args.repeats,
                "run_identity": C.run_identity()}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    checkpoint = Path(C.OUT) / "checkpoint.jsonl"
    header = Path(C.OUT) / "checkpoint_inputs.json"
    rows = []
    if checkpoint.exists():
        with header.open(encoding="utf-8") as stream:
            if json.load(stream)["identity_hash"] != identity_hash:
                raise RuntimeError("Checkpoint belongs to different code/data/parameters")
        with checkpoint.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) > args.repeats:
            raise RuntimeError("Checkpoint longer than requested run")
        for i, row in enumerate(rows):
            if row["seed"] != expected_seed(i):
                raise RuntimeError("Checkpoint seed sequence mismatch")
            if set(row) != {"seed", "n_eval", "ceiling", *[f"a{a}" for a in ALPHAS]} or row["n_eval"] <= 0:
                raise RuntimeError("Checkpoint schema mismatch")
            for alpha in ALPHAS:
                item = row[f"a{alpha}"]
                if item["status"] not in {"grid_satisfied", "fallback_top50_satisfied", "family_infeasible"} or not 0 <= item["coverage"] <= 1 or not np.isfinite(item["mean_records_actual"]) or item["mean_records_actual"] < 0:
                    raise RuntimeError("Invalid checkpoint policy values")
    else:
        runtime.write_json(header, {"identity_hash": identity_hash, "identity": identity})
    for rep in range(len(rows), args.repeats):
        row = one_repeat(table, expected_seed(rep))
        line = json.dumps(row, allow_nan=False)
        with checkpoint.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(row)
        print(f"repeat {rep + 1}/{args.repeats}", flush=True)
    # Recompute the prefix using this repaired input version, never the old R200.
    for i in range(args.prefix_check):
        assert_same(rows[i], one_repeat(table, expected_seed(i)))
    report = {"R": args.repeats, "identity_hash": identity_hash, "prefix_check": "passed",
              "prefix_n": args.prefix_check, "per_alpha": {},
              "scope": "Monte Carlo variation over site splits of this fixed corpus; not new-site population uncertainty or a coverage theorem"}
    flat = []
    for row in rows:
        flat.append({"seed": row["seed"], "n_eval": row["n_eval"], "ceiling": row["ceiling"],
                     **{f"{field}_a{a}": row[f"a{a}"][field] for a in ALPHAS
                        for field in ("coverage", "status", "mean_records_actual")}})
    for a in ALPHAS:
        values = np.array([r[f"a{a}"]["coverage"] for r in rows])
        se = float(values.std(ddof=1) / np.sqrt(len(values)))
        mean = float(values.mean())
        gap = mean - (1 - a)
        p_shortfall = float(norm.cdf(gap / se)) if se > 0 else None
        failures = int((values < 1 - a).sum())
        report["per_alpha"][str(a)] = {"mean_coverage": mean, "monte_carlo_se": se,
                                      "nominal_reference": 1 - a, "gap": gap,
                                      "normal_p_shortfall_approx": p_shortfall,
                                      "normal_test_status": "approximate" if se > 0 else "undefined_zero_monte_carlo_variance",
                                      "one_sided_95_lower_approx": mean - norm.ppf(.95) * se,
                                      "fraction_splits_below_nominal_descriptive": failures / len(values),
                                      "wilson95_descriptive": U.wilson(failures / len(values), len(values)),
                                      "family_infeasible_repeats": sum(r[f"a{a}"]["status"] == "family_infeasible" for r in rows),
                                      "summary_policy_note": "Includes Top50 reference outcomes on infeasible splits; a positive mean gap does not make their CAL constraints feasible"}
    pd.DataFrame(flat).to_csv(Path(C.OUT) / "e9_per_repeat.csv.gz", index=False, compression="gzip")
    U.save_json(C.out_json("e9_repeated_splits.json"), report, "e9_r1000.py", identity)


if __name__ == "__main__":
    main()
