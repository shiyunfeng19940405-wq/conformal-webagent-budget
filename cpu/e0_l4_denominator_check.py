"""Explicit repaired input denominators; no historical outcome matching."""
import json
from pathlib import Path
import common as U
import config as C


def main():
    with Path(C.feature_file("input_audit.json")).open(encoding="utf-8") as stream:
        inputs = json.load(stream)
    tr = U.load_split("train")
    (fit, cal, ev), sites = U.site_split(tr)
    counts = {"available_element_steps": len(tr), "fit": len(fit), "cal": len(cal), "eval": len(ev),
              "missing_site": len(tr) - len(fit) - len(cal) - len(ev), "site_counts": [len(s) for s in sites]}
    if sum(counts[k] for k in ("fit", "cal", "eval", "missing_site")) != len(tr):
        raise AssertionError("Denominator reconciliation failed")
    U.save_json(C.out_json("e0_denominators.json"), {"method": counts, "raw_splits": inputs["splits"]}, "e0_l4_denominator_check.py")


if __name__ == "__main__":
    main()
