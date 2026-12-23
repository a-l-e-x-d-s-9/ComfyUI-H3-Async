"""Replay one trusted, interrupted local decode while ComfyUI is stopped."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from devices import cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy", type=Path)
    parser.add_argument("job", type=Path, help="Trusted job directory containing job.json")
    parser.add_argument("--gpu", required=True, type=int, help="Physical nvidia-smi index")
    parser.add_argument("--run", action="store_true", help="Execute after reviewing the dry run")
    args = parser.parse_args()
    job = args.job.resolve()
    spec = json.loads((job / "job.json").read_text())
    dest = Path(spec["output"])
    if dest.exists() or not dest.is_absolute() or dest.suffix != ".mp4":
        parser.error("Expected an unused absolute MP4 path")
    if not (job / "av.safetensors").is_file() or not (args.comfy / "main.py").is_file():
        parser.error("Check the job and ComfyUI directories")
    selected = next((card for card in cards() if card.index == args.gpu), None)
    if selected is None:
        parser.error("Unknown physical GPU")
    print(selected.label, "→", dest, flush=True)
    if args.run:
        subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("worker.py")), str(job)],
                       cwd=args.comfy.resolve(), env=dict(os.environ, CUDA_VISIBLE_DEVICES=selected.uuid),
                       check=True)


if __name__ == "__main__":
    main()
