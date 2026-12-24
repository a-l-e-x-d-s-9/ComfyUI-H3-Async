"""Check dependencies and install the local extension without changing Torch."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from devices import cards

HERE = Path(__file__).resolve().parent


def check(comfy):
    import safetensors.torch
    import torch
    print("Python", sys.version.split()[0], "Torch", torch.__version__, "safetensors", safetensors.__version__)
    for name in ("vae", "audio_vae"):
        if not (comfy / "comfy/ldm/minimax" / (name + ".py")).is_file():
            raise SystemExit("Select a ComfyUI installation with MiniMax H3 support")
    if not torch.version.cuda:
        raise SystemExit("Use the ComfyUI NVIDIA CUDA Python environment")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install FFmpeg on PATH and restart the terminal")
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True, errors="replace")
    for codec in ("libx264", "aac"):
        if not any(line.split()[1:2] == [codec] for line in encoders.splitlines()):
            raise SystemExit("Missing FFmpeg encoder " + codec)
    devices = cards()
    if not devices:
        raise SystemExit("No NVIDIA devices found")
    for gpu in devices:
        print(gpu.label, f"({gpu.free} MiB free)")
    print("Check model paths in ComfyUI. No model or dependency downloads are needed by this installer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy", type=Path, help="ComfyUI root containing main.py")
    parser.add_argument("--check", action="store_true", help="Only check the environment")
    parser.add_argument("--link", action="store_true", help="Link this checkout instead of copying it")
    args = parser.parse_args()
    comfy = args.comfy.resolve()
    check(comfy)
    if args.check:
        return
    target = comfy / "custom_nodes/ComfyUI-H3-Async"
    if target.resolve() != HERE:
        if target.is_symlink() or target.exists():
            parser.error(f"An installation already exists at {target}. Update that checkout directly.")
        if args.link:
            target.symlink_to(HERE, target_is_directory=True)
        else:
            target.mkdir()
            for name in ("web", "examples"):
                shutil.copytree(HERE / name, target / name)
            for name in ("__init__.py", "devices.py", "worker.py", "recover.py", "LICENSE", "README.md"):
                shutil.copy2(HERE / name, target)
    print("Installed", target, "— restart ComfyUI")


if __name__ == "__main__":
    main()
