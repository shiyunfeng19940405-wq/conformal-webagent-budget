"""Post-hoc repaired test_web evaluation; never described as a new blind test."""
import budget
import common as U
import config as C


def main():
    ctx = budget.train()
    # CAL menus are fixed before loading test_web.
    calibrated = {a: budget.calibrated(ctx, a) for a in (0.10, 0.15)}
    test = U.load_split("test_web")
    rows = {}
    for alpha in calibrated:
        result, _ = budget.evaluate(ctx, alpha, df=test, split="test_web")
        rows[f"alpha2={alpha}"] = result
    U.save_json(C.out_json("e16_testweb_posthoc_repair.json"),
                {"evaluation_role": "post-hoc implementation repair evaluation on previously inspected test_web",
                 "training_populations": ctx["populations"], "per_alpha": rows}, "e16_testweb_unseal.py")


if __name__ == "__main__":
    main()
