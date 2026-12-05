"""Independent recomputation of repaired E17 costs and internal consistency."""
import json
import math
from e17_ablation_f16_no_intent import run_variant
import common as U
import config as C


def main():
    with open(C.input_json("e17_ablation_f16_no_intent_v2.json"), encoding="utf-8") as stream:
        reference = json.load(stream)
    result, checks = {}, []
    for name, cols in (("F16", list(C.F16)), ("F16_no_intent", [c for c in C.F16 if not c.startswith("intent_")])):
        result[name] = run_variant(cols)
        for alpha in (0.10, 0.15):
            label = f"alpha2={alpha}"
            for arm in ("single", "two_stage"):
                for field in ("coverage_full", "mean_records_actual", "mean_unique_uids"):
                    actual, expected = result[name][label][arm][field], reference[name][label][arm][field]
                    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                        raise AssertionError((name, label, arm, field, actual, expected))
                    checks.append([name, label, arm, field])
    U.save_json(C.out_json("e27_cost_actual_v2.json"),
                {"checks_against_same_run_E17": checks, "variants": result,
                 "cost_rule": "b_i=number of records rank<=K; |C_i|=number of unique UIDs"}, "e27_cost_actual.py")


if __name__ == "__main__":
    main()
