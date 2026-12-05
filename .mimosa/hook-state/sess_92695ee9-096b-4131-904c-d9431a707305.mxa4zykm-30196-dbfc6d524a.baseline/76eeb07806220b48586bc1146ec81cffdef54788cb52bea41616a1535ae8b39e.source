"""Pin and verify missing official P0 evidence in a new run directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
from data import replay

REPO = "McGill-NLP/WebLINX-full"


def git_blob(path):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(api, revision, relative, out):
    from huggingface_hub import hf_hub_download
    entries = api.get_paths_info(REPO, [relative], repo_type="dataset", revision=revision)
    if len(entries) != 1 or getattr(entries[0], "size", None) is None:
        return None
    info = entries[0]
    cached = Path(hf_hub_download(REPO, relative, repo_type="dataset", revision=revision))
    digest = runtime.sha256(cached)
    if cached.stat().st_size != info.size:
        raise RuntimeError("Evidence size mismatch")
    lfs = getattr(info, "lfs", None)
    expected = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    if expected and digest != expected or not expected and git_blob(cached) != getattr(info, "blob_id", None):
        raise RuntimeError("Evidence remote digest mismatch")
    dest = runtime.inside(out, relative)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with cached.open("rb") as source, dest.open("xb") as target:
        shutil.copyfileobj(source, target)
        target.flush()
        os.fsync(target.fileno())
    if runtime.sha256(dest) != digest:
        raise RuntimeError("Evidence local transfer mismatch")
    return dest


def main():
    from huggingface_hub import HfApi
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    out = Path(os.environ["WLX_STAGE_OUT"])
    api = HfApi()
    revision = api.dataset_info(REPO).sha
    if not revision:
        raise RuntimeError("Cannot pin evidence revision")
    runtime.require_complete(args.prepared)
    missing, downloaded, checked = [], {}, {}
    for split in ("train", "valid", "test_web"):
        table = pd.read_csv(args.prepared / f"turns2_{split}.csv.gz")
        with (args.prepared / f"official_elements_{split}.json").open(encoding="utf-8") as stream:
            official = {(r["demo"], r["turn"]): r for r in json.load(stream)}
        for demo, group in table[table.has_pos == 0].groupby("demo"):
            local_events, rp = replay.events(args.raw, demo)
            if local_events is None:
                relative = f"demonstrations/{demo}/replay.json"
                rp = fetch(api, revision, relative, out)
                if rp is None:
                    missing.append({"split": split, "demo": demo, "file": relative, "reason": "absent_at_pinned_revision"})
                    continue
                downloaded[relative] = runtime.sha256(rp)
                with rp.open(encoding="utf-8") as stream:
                    local_events = json.load(stream)["data"]
            checked[str(rp)] = runtime.sha256(rp)
            for row in group.itertuples():
                key = (demo, row.turn)
                if key not in official:
                    continue
                target = official[key]
                event = replay.official_event(local_events, row.turn, target["uid"], target["intent"])
                page = replay.page_name(event)
                if page is None:
                    continue
                number = int(page.split("-")[1])
                for relative in (f"bboxes/bboxes-{number}.json", f"pages/{page}"):
                    remote = f"demonstrations/{demo}/{relative}"
                    local = replay.find(args.raw, demo, relative)
                    if local:
                        checked[str(local)] = runtime.sha256(local)
                    elif remote not in downloaded and not (out / remote).exists():
                        path = fetch(api, revision, remote, out)
                        if path is None:
                            missing.append({"split": split, "demo": demo, "turn": row.turn, "file": remote, "reason": "absent_at_pinned_revision"})
                        else:
                            downloaded[remote] = runtime.sha256(path)
            print("evidence", split, demo, flush=True)
    runtime.write_json(out / "evidence_manifest.json", {"repo": REPO, "revision": revision,
                       "downloaded": downloaded, "checked_local": checked, "unavailable": missing,
                       "note": "Unavailable files remain unknown; no all-verified or coder-agreement claim"})


if __name__ == "__main__":
    main()
