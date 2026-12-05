"""Portable cloud run IO; every phase has its own validated, exclusive directory."""
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import importlib.metadata

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("WLX_DATA", ROOT.parent / "weblinx_data")).resolve()
VARIANT = os.environ.get("WLX_VARIANT", "clip10")
if VARIANT != "clip10":
    raise ValueError("Only the clip10 main recipe is supported")
RUN = Path(os.environ.get("WLX_GPU_RUN", ROOT / "runs" / "qwen35_9b_clip10_r3")).resolve()
with (ROOT / "freeze.json").open(encoding="utf-8") as stream:
    FREEZE = json.load(stream)
if FREEZE["train"]["grad_clip"] != 10:
    raise ValueError("The main recipe requires grad_clip=10")
SEED = int(FREEZE["seed"])
MODEL = Path(os.environ.get("WLX_MODEL", ROOT / FREEZE["model_local_dir"])).resolve()


def inside(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if root not in target.parents:
        raise ValueError(f"GPU path outside root: {relative}")
    return target


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def fresh(phase):
    folder = RUN / phase
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def publish(folder, metadata):
    metadata = {"kind": "research_gpu_phase", **metadata}
    files = {str(p.relative_to(folder)).replace("\\", "/"): sha(p)
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "COMPLETE.json"}
    if not files:
        raise RuntimeError("Empty phase")
    write_json(folder / "COMPLETE.json", {"status": "complete", "files": files, "metadata": metadata})


def require(phase):
    folder = RUN / phase
    with (folder / "COMPLETE.json").open(encoding="utf-8") as stream:
        result = json.load(stream)
    if result.get("status") != "complete":
        raise RuntimeError(f"Incomplete GPU phase {phase}")
    for name, digest in result["files"].items():
        path = (folder / name).resolve()
        if folder.resolve() not in path.parents or sha(path) != digest:
            raise RuntimeError(f"GPU fingerprint mismatch: {path}")
    current = provenance()
    for field in ("variant", "configuration", "source_hashes", "base_model_identity", "template", "environment"):
        if result["metadata"].get(field) != current[field]:
            raise RuntimeError(f"GPU {field} changed since phase {phase}; start a new run")
    return folder, result


def keys(records):
    result = [(r["demo"], int(r["turn"])) for r in records]
    if len(result) != len(set(result)):
        raise ValueError("Duplicate GPU step keys")
    return set(result)


def load_records(split):
    folder, manifest = require("data")
    with (folder / f"{split}_records.json").open(encoding="utf-8") as stream:
        records = json.load(stream)
    keys(records)
    if not records:
        raise ValueError(f"Empty GPU {split}")
    for rec in records:
        rec["shot"] = str(inside(RAW, rec["shot_relative"]))
        if sha(rec["shot"]) != rec["shot_sha256"]:
            raise RuntimeError(f"Screenshot changed: {rec['demo']}/{rec['turn']}")
    return records, manifest


def prompt(query, candidate):
    return (f"{query}\nCandidate element: {candidate['doc']}\n"
            "Question: is this element the correct target for the instruction? Reply with exactly 1 or 0.")


def image(path):
    from PIL import Image
    with Image.open(path) as img:
        return img.convert("RGB")


def sample_group(rec, rng, config):
    positive = [c for c in rec["candidates"] if c["label"] == 1]
    negatives = [c for c in rec["candidates"] if c["label"] == 0]
    if not positive or len({c["uid"] for c in positive}) != 1:
        raise ValueError("Training group requires one target UID")
    n = int(config["candidates_per_step"]) - 1
    hard = sorted(negatives, key=lambda c: c["rank"])[:min(int(config["hard_negatives"]), n)]
    used = {c["record_id"] for c in hard}
    rest = [c for c in negatives if c["record_id"] not in used]
    rng.shuffle(rest)
    group = [positive[0]] + hard + rest[:max(0, n - len(hard))]
    if sum(c["label"] for c in group) != 1 or len(group) < 2:
        raise ValueError("Degenerate training candidate group")
    return group


@lru_cache(maxsize=1)
def base_model_identity():
    if not MODEL.is_dir():
        raise FileNotFoundError(f"Verified base model directory missing: {MODEL}")
    files = [p for p in MODEL.rglob("*") if p.is_file() and ".cache" not in p.relative_to(MODEL).parts]
    required = {"config.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"}
    if not required.issubset({p.name for p in files}) or not any(p.suffix == ".safetensors" for p in files):
        raise RuntimeError("Base model directory is incomplete")
    identity = {p.relative_to(MODEL).as_posix(): sha(p) for p in sorted(files)}
    marker = MODEL / "model_source.json"
    if not marker.is_file():
        raise RuntimeError("Missing model_source.json; run download_model.py or its --verify-existing mode")
    with marker.open(encoding="utf-8") as stream:
        source = json.load(stream)
    if source["repo_id"] != FREEZE["model_id"] or source.get("revision") != FREEZE["model_revision"] or not source.get("files"):
        raise RuntimeError("Wrong or incomplete base-model source manifest")
    for name, digest in source["files"].items():
        if identity.get(name) != digest:
            raise RuntimeError(f"Base model source fingerprint mismatch: {name}")
    return identity


_MODEL_STATS = None


def checked_model_identity():
    global _MODEL_STATS
    signature = tuple((p.relative_to(MODEL).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                      for p in sorted(MODEL.rglob("*")) if p.is_file() and ".cache" not in p.relative_to(MODEL).parts)
    if _MODEL_STATS is not None and signature != _MODEL_STATS:
        raise RuntimeError("Base model files changed during this phase")
    _MODEL_STATS = signature
    return base_model_identity()


def provenance():
    return {"variant": VARIANT, "configuration": FREEZE,
            "source_hashes": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "template": FREEZE["template"], "base_model": str(MODEL),
            "base_model_identity": checked_model_identity(), "seed": SEED,
            "environment": {name: importlib.metadata.version(name) for name in
                            ("torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "huggingface-hub", "Pillow", "numpy", "scikit-learn")}}
