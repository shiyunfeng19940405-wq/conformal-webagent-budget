"""Pure Oracle arm protocol shared by GPU construction and CPU import validation."""

K = 50


def build_arms(rec, rng):
    pool = rec["candidates"]
    positive = [c for c in pool if c["label"] == 1]
    if not positive or len({c["uid"] for c in positive}) != 1:
        raise ValueError("Oracle requires one target UID")
    target = positive[0]
    negative = [c for c in pool if c["label"] == 0]
    return {"main": [target] + negative[:K - 1],
            "adjacent": [target] + [c for c in negative if c["rank"] > target["rank"]][:K - 1],
            "random": [target] + rng.sample(negative, min(K - 1, len(negative)))}


def restoration(rec, arms):
    target = next(c for c in rec["candidates"] if c["label"])
    if target["rank"] > K:
        return {"applicable": False}
    natural = rec["candidates"][:K]
    main = arms["main"]
    equal = {c["uid"] for c in natural} == {c["uid"] for c in main}
    ranks = [c["rank"] for c in rec["candidates"]]
    uids = [c["uid"] for c in rec["candidates"]]
    ties, duplicates = len(set(ranks)) != len(ranks), len(set(uids)) != len(uids)
    target_missing = not any(c["label"] for c in natural)
    multiple_targets = sum(c["label"] for c in natural) > 1
    explained_boundary = target_missing and len(natural) == K and natural[-1]["rank"] == target["rank"]
    if not equal and not (explained_boundary or multiple_targets):
        raise AssertionError(f"Unexplained main-arm restoration failure {rec['demo']}/{rec['turn']}")
    return {"applicable": True, "uid_set_equal_stable_first50": equal,
            "has_rank_ties": ties, "has_duplicate_uids": duplicates,
            "explanation": "identical_uid_set" if equal else "target_excluded_by_stable_boundary_tie" if explained_boundary else "duplicate_target_records_replaced_by_negatives",
            "natural_rank_le50_records": sum(c["rank"] <= 50 for c in rec["candidates"]),
            "main_records": len(main),
            "note": "Oracle uses target plus at most 49 negative records; budget policy uses all rank<=K records. These are distinct set protocols."}
