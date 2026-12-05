"""E25: common-cap sensitivity; actual candidate sizes are not matched."""
import json
import numpy as np
import common as U
import config as C
from ranking import validate_pool, rank_rr

CAP = 41


def rr_and_size(pool, score_col, cap):
    validate_pool(pool)
    pos = [r for r in pool if r[2] == 1]
    if len(pos) != 1:
        raise ValueError("Oracle arm must contain exactly one positive record")
    neg = [r for r in pool if r[2] == 0]
    rows = pos + neg[:cap - 1] if cap else list(pool)
    return rank_rr([r[2] for r in rows], [r[score_col] for r in rows]), len(rows)


def main():
    with open(C.gpu_file("e5_oracle_scores.json"), encoding="utf-8") as stream:
        records = json.load(stream)
    elem = U.load_elem_keys("valid")[0]
    C.runtime.keyset(records)
    result = {"cap": CAP, "positioning": "same maximum 41, not matched realized sizes; size confounding remains", "arms": {}}
    for column, tag in ((1, "model"), (3, "retrieval")):
        for arm in ("main", "adjacent"):
            groups = {0: [], 1: []}
            for rec in records:
                if (rec["demo"], int(rec["turn"])) not in elem:
                    raise ValueError("Non-element GPU input")
                pool = rec["arms"][arm]
                s = int(min(r[4] for r in pool if r[2]) <= 50)
                full, _ = rr_and_size(pool, column, None)
                capped, size = rr_and_size(pool, column, CAP)
                groups[s].append((full, capped, size))
            means = {}
            for s, values in groups.items():
                a = np.asarray(values)
                means[s] = {"n": len(a), "uncapped_rr": float(a[:, 0].mean()) if len(a) else None,
                            "capped_rr": float(a[:, 1].mean()) if len(a) else None,
                            "mean_actual_size": float(a[:, 2].mean()) if len(a) else None,
                            "n_below_cap": int((a[:, 2] < CAP).sum()) if len(a) else 0}
            def difference(field):
                return means[1][field] - means[0][field] if means[1]["n"] and means[0]["n"] else None
            result["arms"][f"{arm}_{tag}"] = {"groups": means, "delta_uncapped": difference("uncapped_rr"),
                                                 "delta_cap41": difference("capped_rr")}
    U.save_json(C.out_json("e25_adjacent_sizematch_v2.json"), result, "e25_adjacent_sizematch.py")


if __name__ == "__main__":
    main()
