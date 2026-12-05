"""Calculate agreement from two actual independent coding CSV files."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for row in rows:
        key = (row["split"], row["demo"], int(row["turn"]))
        if key in out or not row.get("category"):
            raise ValueError("Duplicate or unlabeled coding row")
        out[key] = row["category"]
    if not out:
        raise ValueError("Empty coding file")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coder-a", type=Path, required=True)
    p.add_argument("--coder-b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    x, y = load(a.coder_a), load(a.coder_b)
    if x.keys() != y.keys():
        raise ValueError("Independent coder key sets differ")
    labels = set(x.values()) | set(y.values())
    n = len(x)
    po = sum(x[k] == y[k] for k in x) / n
    pe = sum(sum(v == lab for v in x.values()) * sum(v == lab for v in y.values()) for lab in labels) / n**2
    runtime.write_json(a.out, {"n": n, "agreement": po, "cohen_kappa": (po - pe) / (1 - pe) if pe < 1 else None,
                             "kappa_status": "ok" if pe < 1 else "not_identifiable_single_category",
                             "coder_files": {str(a.coder_a): runtime.sha256(a.coder_a), str(a.coder_b): runtime.sha256(a.coder_b)},
                             "disagreements": [{"key": list(k), "a": x[k], "b": y[k]} for k in x if x[k] != y[k]]})


if __name__ == "__main__":
    main()
