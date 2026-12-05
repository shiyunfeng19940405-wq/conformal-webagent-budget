"""Pin repository commits before transfer; validate each file before publication."""
import hashlib
import json
from pathlib import Path
import shutil
import os
import tempfile
import gpu_common as G


def git_blob_sha(path):
    h = hashlib.sha1()
    path = Path(path)
    h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    repos = ["McGill-NLP/WebLINX-full", "McGill-NLP/WebLINX"]
    revisions = {repo: api.dataset_info(repo).sha for repo in repos}
    if not all(revisions.values()):
        raise RuntimeError("Repository revision unavailable")
    G.RAW.mkdir(parents=True, exist_ok=True)
    revision_path = G.RAW / "repaired_revisions.json"
    if revision_path.exists():
        with revision_path.open(encoding="utf-8") as stream:
            revisions = json.load(stream)["revisions"]
        if set(revisions) != set(repos) or not all(revisions.values()):
            raise RuntimeError("Invalid existing revision manifest")
    else:
        G.write_json(revision_path, {"revisions": revisions})
    with (G.ROOT / "manifests" / "demo_subset.json").open(encoding="utf-8") as stream:
        subset = json.load(stream)
    with (G.ROOT / "manifests" / "data_manifest.json").open(encoding="utf-8") as stream:
        known = json.load(stream)
    requests = [(repos[0], f"candidates/{s}.jsonl", f"candidates/{s}.jsonl", known["candidates"][f"{s}.jsonl"])
                for s in ("train", "valid")]
    requests += [(repos[1], f"data/{s}.csv", f"csv/data_{s}.csv", known["csv"][f"data_{s}.csv"])
                 for s in ("train", "valid")]
    requests.append((repos[0], "splits.json", "splits.json", known["splits.json"]))
    demos = set(subset["train_demos"] + subset["valid_demos"])
    for demo in sorted(demos):
        tree = api.list_repo_tree(repos[0], path_in_repo=f"demonstrations/{demo}", repo_type="dataset", revision=revisions[repos[0]], recursive=True)
        for info in tree:
            name = info.path
            if name.endswith("/replay.json") or "/screenshots/" in name and name.endswith(".png"):
                requests.append((repos[0], name, name, {}))
    downloaded = {}
    for repo, filename, relative, expected in requests:
        infos = api.get_paths_info(repo, [filename], repo_type="dataset", revision=revisions[repo])
        if len(infos) != 1 or getattr(infos[0], "size", None) is None:
            raise RuntimeError(f"Remote file metadata missing {filename}")
        info = infos[0]
        dest = G.RAW / relative
        cached = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revisions[repo]))
        digest = G.sha(cached)
        if cached.stat().st_size != info.size or expected.get("size", info.size) != info.size:
            raise RuntimeError(f"File size mismatch {filename}")
        if expected.get("sha256") and digest != expected["sha256"]:
            raise RuntimeError(f"Frozen raw-data SHA mismatch {filename}")
        lfs = getattr(info, "lfs", None)
        remote_sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        if remote_sha:
            if digest != remote_sha:
                raise RuntimeError(f"LFS SHA mismatch {filename}")
        elif not getattr(info, "blob_id", None) or git_blob_sha(cached) != info.blob_id:
            raise RuntimeError(f"Git blob verification failed {filename}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if G.sha(dest) != digest:
                raise FileExistsError(f"Existing raw data differs: {dest}")
        else:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as target:
                part = Path(target.name)
                with cached.open("rb") as source:
                    shutil.copyfileobj(source, target, 4 * 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            if G.sha(part) != digest:
                raise RuntimeError(f"Local transfer mismatch {part}")
            os.link(part, dest)  # Exclusive final creation; never publish a partial download.
            part.unlink()
        downloaded[relative] = digest
        print("verified", relative, flush=True)
    for demo in demos:
        if not (G.RAW / "demonstrations" / demo / "replay.json").is_file():
            raise RuntimeError(f"Required replay absent after download: {demo}")
    folder = G.fresh("download")
    G.write_json(folder / "download_manifest.json", {"revisions": revisions, "files": downloaded})
    G.publish(folder, {"revisions": revisions})
    print("01 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
