"""Explicit ordered cloud phases. Failed phases never acquire COMPLETE markers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PHASES = {"env": "00_verify_env.py", "download": "01_download_data.py", "build": "02_build_dataset.py",
          "preflight": "00b_model_preflight.py",
          "train": "03_train_qlora.py", "score": "04_score_eval.py", "oracle": "e5_oracle_cloud_score.py"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=[*PHASES, "all"])
    parser.add_argument("--variant", choices=["clip10"], default="clip10")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if sys.flags.optimize:
        raise RuntimeError("Do not use python -O")
    env = os.environ.copy()
    env["WLX_VARIANT"] = args.variant
    env["PYTHONUTF8"] = "1"
    env["WLX_GPU_RUN"] = str((args.run_dir or ROOT / "runs" / "qwen35_9b_clip10_r3").resolve())
    if args.data:
        env["WLX_DATA"] = str(args.data.resolve())
    if args.model:
        env["WLX_MODEL"] = str(args.model.resolve())
    phases = ["env", "build", "preflight", "train", "score", "oracle"] if args.phase == "all" else [args.phase]
    for phase in phases:
        run = Path(env["WLX_GPU_RUN"])
        run.mkdir(parents=True, exist_ok=True)
        log = run / f"{phase}.log"
        if log.exists():
            raise FileExistsError(f"Phase log already exists; inspect failure or use a fresh run: {log}")
        with log.open("x", encoding="utf-8") as stream:
            command = [sys.executable, "-u", str(ROOT / "scripts" / PHASES[phase])]
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
        if code:
            raise RuntimeError(f"GPU phase {phase} failed with exit code {code}; no next phase started")


if __name__ == "__main__":
    main()
