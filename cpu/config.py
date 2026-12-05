"""v3.6 repaired run configuration. Historical results are never inputs."""
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import runtime

RUN_ROOT = Path(os.environ.get("WLX_RUN_ROOT", PACKAGE / "runs" / "repair_20261002_qwen35_9b_r3")).resolve()
BASE = str(Path(os.environ.get("WLX_DATA", PACKAGE / "weblinx_data")).resolve())
FEATURE_DIR = RUN_ROOT / "prepared"
OUT = os.environ.get("WLX_STAGE_OUT")
if not OUT:
    raise RuntimeError("Use run.py; WLX_STAGE_OUT must identify a fresh transactional stage.")
OUT = str(Path(OUT).resolve())
Path(OUT).mkdir(parents=True, exist_ok=True)

KS = [5, 10, 20, 50]
K_MAX = 50
ALPHA2, ALPHA1, BETA_RELEASE = 0.10, 0.05, 0.50
SPLIT_SEED = 0
SPLIT_FRACS = (0.5, 0.25)
SCORE_FEATS = ["s1", "s2", "gap", "ent10", "mean10"]
BASE5 = ["n_cand", "instr_len", "ndlg", "vp_h", "vp_w"]
NEW2 = ["vis_ratio", "tag_div"]
INTENT = ["intent_click", "intent_text_input", "intent_submit", "intent_change"]
F16 = BASE5 + SCORE_FEATS + INTENT + NEW2
F5 = BASE5
BOOT_B, BOOT_SEED = 2000, 7
R_REPEATS_DEFAULT, R_REPEATS_QUICK = 1000, 20
ELEMENT_INTENTS = {"click", "text_input", "submit", "change"}


def out_json(name):
    return str(runtime.inside(OUT, name))


def input_json(name):
    return str(runtime.cpu_input(RUN_ROOT, name))


def feature_file(name):
    runtime.require_complete(FEATURE_DIR)
    return str(runtime.inside(FEATURE_DIR, name))


def gpu_file(name, variant="clip10"):
    if variant != "clip10":
        raise ValueError("Only the clip10 main recipe is supported")
    folder = RUN_ROOT / "gpu" / variant
    runtime.require_complete(folder)
    return str(runtime.inside(folder, name))


def run_identity():
    return {"version": "v3.6-repair-20261002-qwen35-9b-r3", "run_root": str(RUN_ROOT),
            "data_root": BASE, "prepared_manifest": runtime.sha256(FEATURE_DIR / "COMPLETE.json")}
