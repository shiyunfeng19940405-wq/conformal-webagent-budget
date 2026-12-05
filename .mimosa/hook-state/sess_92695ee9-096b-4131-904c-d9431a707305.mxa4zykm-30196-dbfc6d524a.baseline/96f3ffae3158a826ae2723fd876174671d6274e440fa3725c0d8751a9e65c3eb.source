"""Pin and verify the declared base-model repository before cloud training."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parent


def cached_file(cache, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or any(p in {"..", "."} or ":" in p or "\\" in p for p in relative.parts):
        raise ValueError("Invalid model repository path")
    # HF snapshots link to sibling blobs; the remote content hash verifies that target.
    source = Path(cache).joinpath(*relative.parts)
    if not source.is_file():
        raise FileNotFoundError(source)
    return source


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def blob(path):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import HfApi, snapshot_download
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision")
    p.add_argument("--verify-existing", action="store_true")
    a = p.parse_args()
    with (ROOT / "freeze.json").open(encoding="utf-8") as stream:
        configuration = json.load(stream)
    repo = configuration["model_id"]
    pinned = configuration["model_revision"]
    if a.revision and a.revision != pinned:
        raise ValueError("--revision must match freeze.json; changing weights requires a new configuration and run")
    api = HfApi()
    revision = api.model_info(repo, revision=pinned).sha
    if revision != pinned:
        raise RuntimeError("Model repository revision differs from the pinned revision")
    if (a.out / "model_source.json").exists():
        raise FileExistsError("Verified model manifest already exists; do not overwrite")
    if not a.verify_existing:
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError("Model destination nonempty; use a fresh directory or --verify-existing")
        a.out.mkdir(parents=True, exist_ok=True)
        cache = Path(snapshot_download(repo_id=repo, revision=revision,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken"]))
    else:
        cache = a.out
    files = {}
    for info in api.list_repo_tree(repo, repo_type="model", revision=revision, recursive=True):
        if getattr(info, "size", None) is None or Path(info.path).suffix not in {".json", ".safetensors", ".jinja", ".txt", ".model", ".tiktoken"}:
            continue
        name = info.path
        source = cached_file(cache, name)
        digest = sha(source)
        lfs = getattr(info, "lfs", None)
        expected = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if source.stat().st_size != info.size or expected and digest != expected or not expected and blob(source) != getattr(info, "blob_id", None):
            raise RuntimeError(f"Model remote verification failed: {name}")
        if not a.verify_existing:
            dest = a.out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
            if sha(dest) != digest:
                raise RuntimeError(f"Model copy verification failed: {name}")
        files[name] = digest
        print("MODEL VERIFIED", name, flush=True)
    if not files or not any(name.endswith(".safetensors") for name in files):
        raise RuntimeError("Model weights missing")
    required = {"config.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja"}
    if not required.issubset(files):
        raise RuntimeError("Model processor/template files missing")
    with (a.out / "config.json").open(encoding="utf-8") as stream:
        model_config = json.load(stream)
    if model_config.get("model_type") != configuration["model_type"]:
        raise RuntimeError("Downloaded model architecture differs from freeze.json")
    with (a.out / "model_source.json").open("x", encoding="utf-8") as stream:
        json.dump({"repo_id": repo, "revision": revision, "files": files}, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("MODEL SOURCE COMPLETE", repo, revision, flush=True)


if __name__ == "__main__":
    main()
