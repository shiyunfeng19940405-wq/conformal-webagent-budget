"""Known-site two-level moment approximation, as retained in v3.6; no GLMM claim."""
import numpy as np
import common as U
import config as C


def main():
    raw = U.load_split("train")
    table = raw[raw.website.notna() & raw.website.ne("")]
    p = float(table.cov50.mean())
    groups = table.groupby("website").cov50
    demos = table.groupby(["website", "demo"]).cov50
    if not 0 < p < 1 or len(groups) < 2 or len(demos) < 2:
        result = {"status": "not_estimable", "ICC_observed": None, "design_effect_approx": None}
    else:
        variance = p * (1 - p)
        site_raw = float(groups.mean().var(ddof=1))
        noise = float(np.mean(variance / groups.size()))
        signal = max(0.0, site_raw - noise)
        icc_raw = signal / variance
        icc = min(1.0, icc_raw)
        mean_size = len(table) / len(groups)
        result = {"status": "estimated", "site_mean_variance": site_raw, "binomial_noise_approx": noise,
                  "ICC_observed_unclipped": icc_raw, "ICC_observed": icc,
                  "design_effect_approx": 1 + (mean_size - 1) * icc,
                  "mean_steps_per_site": mean_size,
                  "demo_mean_variance": float(demos.mean().var(ddof=1))}
    U.save_json(C.out_json("e12_glmm_variance.json"),
                {"method": "moment_approximation", "population": "known-site official element steps with candidate records",
                 "n": len(table), "missing_site_excluded_n": len(raw) - len(table), "p_cov50": p,
                 **result, "note": "Pooled-binomial noise subtraction and unequal-cluster design-effect formula are descriptive approximations; no exchangeability proof, no GLMM fit, no EB guarantee."},
                "e12_glmm_variance.py")


if __name__ == "__main__":
    main()
