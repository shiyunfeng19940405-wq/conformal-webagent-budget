"""Descriptive site heterogeneity. Holm family is computed from new data in E28."""
import numpy as np
from scipy.stats import chi2
import common as U
import config as C


def main():
    table = U.load_split("train")
    known = table[table.website.notna() & table.website.ne("")]
    rows = []
    for K in C.KS:
        groups = known.groupby("website")[f"cov{K}"].agg(["mean", "size"])
        p = float(known[f"cov{K}"].mean())
        if len(groups) < 2 or not 0 < p < 1:
            rows.append({"K": K, "status": "not_estimable", "Q": None, "I2": None})
            continue
        Q = float(np.sum(groups["size"] * (groups["mean"] - p)**2) / (p * (1 - p)))
        dof = len(groups) - 1
        rows.append({"K": K, "Q": Q, "df": dof, "I2": max(0, (Q - dof) / Q) if Q else 0,
                     "binomial_reference_p_descriptive": float(chi2.sf(Q, dof))})
    U.save_json(C.out_json("e14_discipline_pack.json"),
                {"known_site_n": len(known), "excluded_missing_site_n": len(table) - len(known),
                 "heterogeneity": rows, "holm_source": "repaired E28 only",
                 "note": "Q binomial reference ignores within-demo correlation; descriptive evidence only. Primary alpha2=.10; .15 is a retained data-informed comparison point."},
                "e14_discipline_pack.py")


if __name__ == "__main__":
    main()
