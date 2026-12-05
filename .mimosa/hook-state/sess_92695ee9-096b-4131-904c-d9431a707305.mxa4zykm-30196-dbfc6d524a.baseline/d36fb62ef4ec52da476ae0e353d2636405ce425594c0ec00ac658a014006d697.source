"""Report the retained alpha2=0.15 comparison point; no old outcome is assumed."""
import budget
import common as U
import config as C


def main():
    ctx = budget.train()
    result, _ = budget.evaluate(ctx, 0.15)
    reference, _ = budget.evaluate(ctx, 0.10)
    U.save_json(C.out_json("e15_working_point_v2.json"),
                {"populations": ctx["populations"], "working_point": result, "alpha2_0.10": reference,
                 "selection_note": "0.15 retained from the data-informed historical rule as a comparison point; its repaired performance remains to be measured"},
                "e15_working_point.py")


if __name__ == "__main__":
    main()
