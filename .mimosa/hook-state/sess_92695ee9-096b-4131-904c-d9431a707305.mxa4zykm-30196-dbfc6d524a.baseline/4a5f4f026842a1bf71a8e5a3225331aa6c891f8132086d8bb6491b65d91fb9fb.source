"""F16 and twelve-feature ablation, with actual costs and paired cluster intervals."""
import budget
import common as U
import config as C


def run_variant(cols):
    ctx = budget.train(cols)
    out = {"populations": ctx["populations"], "cols": cols}
    for alpha in (0.10, 0.15):
        result, arrays = budget.evaluate(ctx, alpha)
        if alpha == 0.10:
            mix, cov = budget.mixture(ctx["ev"], arrays)
            boot = U.two_stage_boot(ctx["ev"], {"difference": arrays["single"].astype(float) - cov})
            result["mixture"] = mix
            result["adaptive_minus_mixture"] = boot["difference"]
        out[f"alpha2={alpha}"] = result
    return out


def main():
    cols12 = [c for c in C.F16 if not c.startswith("intent_")]
    assert len(cols12) == 12
    U.save_json(C.out_json("e17_ablation_f16_no_intent_v2.json"),
                {"F16": run_variant(list(C.F16)), "F16_no_intent": run_variant(cols12)},
                "e17_ablation_f16_no_intent.py")


if __name__ == "__main__":
    main()
