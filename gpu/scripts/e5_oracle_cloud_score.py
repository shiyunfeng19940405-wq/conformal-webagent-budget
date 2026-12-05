"""Oracle arms reuse the same validated independent-candidate scalar scores as 04.

The model prompt contains one candidate and the step context. Arm construction changes
the candidate set, not any candidate's input. Reusing full-pool scalars therefore keeps
one fixed scorer and eliminates a second GPU pass and batch-rounding inconsistencies.
Fusion standardization is still recomputed within each arm by CPU analysis.
"""
import json
import random
import gpu_common as G
from oracle_protocol import build_arms, restoration


def main():
    records, _ = G.load_records("valid")
    score_dir, score_manifest = G.require("score")
    with (score_dir / "valid_scores.json").open(encoding="utf-8") as stream:
        scored = json.load(stream)
    if G.keys(records) != G.keys(scored):
        raise AssertionError("Natural/Oracle step keys differ")
    natural = {(r["demo"], r["turn"]): r["scores"] for r in scored}
    folder = G.fresh("oracle")
    results, diagnostics = [], []
    rng = random.Random(G.SEED)
    for rec in records:
        source = natural[(rec["demo"], rec["turn"])]
        if len(source) != len(rec["candidates"]):
            raise AssertionError("Full-pool score record count mismatch")
        values = {}
        for candidate, score in zip(rec["candidates"], source):
            if [candidate["uid"], candidate["label"], candidate["score"], candidate["rank"]] != [score[0], score[2], score[3], score[4]]:
                raise AssertionError("Full-pool score record order mismatch")
            values[candidate["record_id"]] = score
        arms = build_arms(rec, rng)
        diagnostic = restoration(rec, arms)
        diagnostics.append({"demo": rec["demo"], "turn": rec["turn"], **diagnostic})
        results.append({"demo": rec["demo"], "turn": rec["turn"],
                        "arms": {name: [values[c["record_id"]] for c in pool] for name, pool in arms.items()}})
    G.write_json(folder / "e5_oracle_scores.json", results)
    G.write_json(folder / "oracle_audit.json", {"steps": diagnostics, "scoring": "reuse identical independent-candidate scalars from this run's completed 04; no new model selection", "score_manifest": score_manifest})
    G.publish(folder, G.provenance())
    print("E5 ORACLE COMPLETE", len(results), flush=True)


if __name__ == "__main__":
    main()
