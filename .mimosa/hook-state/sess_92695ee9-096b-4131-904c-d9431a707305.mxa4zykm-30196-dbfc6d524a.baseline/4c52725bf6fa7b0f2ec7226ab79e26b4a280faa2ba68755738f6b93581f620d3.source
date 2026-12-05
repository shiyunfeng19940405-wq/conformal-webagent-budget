"""Full-pool scoring with exactly preserved step and candidate-record denominators."""
import math
import gpu_common as G
import vl_model as V


def rr(scores, column, k=50):
    order = sorted(scores, key=lambda x: -x[column])[:k]
    return next((1 / rank for rank, row in enumerate(order, 1) if row[2] == 1), 0.0)


def main():
    records, data_manifest = G.load_records("valid")
    _, train_manifest = G.require("train")
    folder = G.fresh("score")
    model, processor, one, zero = V.load()
    results = []
    for i, rec in enumerate(records):
        img = G.image(rec["shot"])
        scored = []
        batch = G.FREEZE["input"]["score_batch_size"]
        for index in range(0, len(rec["candidates"]), batch):
            chunk = rec["candidates"][index:index + batch]
            values = V.score_batch(model, processor, one, zero, img, [G.prompt(rec["query"], c) for c in chunk])
            scored.extend([[c["uid"], value, c["label"], c["score"], c["rank"]] for c, value in zip(chunk, values)])
        img.close()
        if len(scored) != len(rec["candidates"]) or not any(x[2] for x in scored):
            raise AssertionError("Scored candidate/label denominator mismatch")
        results.append({"demo": rec["demo"], "turn": rec["turn"], "scores": scored})
        if (i + 1) % 20 == 0:
            print(f"score {i + 1}/{len(records)}", flush=True)
    if G.keys(results) != G.keys(records):
        raise AssertionError("Missing/extra scored steps")
    import numpy as np
    from sklearn.metrics import roc_auc_score
    model_rr = np.array([rr(r["scores"], 1) for r in results])
    retrieval_rr = np.array([rr(r["scores"], 3) for r in results])
    d = (model_rr - retrieval_rr) * 100
    rng = np.random.default_rng(G.SEED)
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = map(float, np.percentile(draws, [2.5, 97.5]))
    flat = [x for r in results for x in r["scores"]]
    auc = float(roc_auc_score([x[2] for x in flat], [x[1] for x in flat]))
    gate = G.FREEZE["gate"]
    report = {"cond_mrr50_model": float(model_rr.mean()), "cond_mrr50_baseline": float(retrieval_rr.mean()),
              "delta_pp": float(d.mean()), "delta_pp_ci95": [lo, hi], "candidate_auc": auc,
              "delta_ci_excludes_zero": lo > 0 or hi < 0,
              "delta_direction": "positive" if lo > 0 else "negative" if hi < 0 else "not_detected",
              "n_turns": len(records), "interval_note": "turn bootstrap diagnostic; formal clustered comparisons are recomputed in CPU E28",
              "gate_criterion_met": bool(d.mean() >= gate["pass_delta_pp"] or auc >= gate["alt_pass_auc"]),
              "gate_note": "AUC alternative does not imply positive MRR superiority",
              "data_manifest": data_manifest, "training_manifest": train_manifest}
    if not math.isfinite(auc):
        raise FloatingPointError("Nonfinite candidate AUC")
    G.load_records("valid")
    G.write_json(folder / "valid_scores.json", results)
    G.write_json(folder / "gate_report.json", report)
    G.publish(folder, G.provenance())
    print("04 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
