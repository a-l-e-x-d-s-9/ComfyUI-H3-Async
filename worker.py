"""Isolated MiniMax H3 decode job. Run with the ComfyUI venv and working directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def encode(spec, frames, waveform):
    """Mux once and publish only a completed file, never overwrite another render."""
    import torch

    dest = Path(spec["output"])
    if dest.exists():
        raise FileExistsError(dest)
    n, height, width, channels = frames.shape
    if channels != 3 or waveform.shape[:2] != (1, 2):
        raise ValueError("Expected RGB frames and one stereo track")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".h3-") as tmp:
        mp4 = Path(tmp) / "render.mp4"
        audio = Path(tmp) / "audio.f32"
        waveform[0].T.float().contiguous().numpy().tofile(audio)
        tags = Path(tmp) / "tags.txt"
        with tags.open("w") as stream:
            stream.write(";FFMETADATA1\n")
            for key, value in spec["metadata"].items():
                if not key.replace("_", "").isalnum():
                    continue
                data = json.dumps(value)
                for char in ("\\", "=", ";", "#"):
                    data = data.replace(char, "\\" + char)
                stream.write(f"{key}={data}\n")
        fps = int(spec.get("fps", 24))
        if not 1 <= fps <= 120:
            raise ValueError("Unsupported frame rate")
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", "24", "-i", "pipe:0", "-f", "f32le",
               "-ar", "32000", "-ac", "2", "-i", str(audio), "-f", "ffmetadata", "-i", str(tags),
               "-map", "0:v", "-map", "1:a", "-map_metadata", "2", "-movflags", "use_metadata_tags+faststart",
               "-c:v", "libx264", "-preset", spec.get("preset", "medium"), "-threads", "4", "-crf", str(spec["crf"]), "-pix_fmt", "yuv420p",
               "-vf", f"fps={fps},scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_trc", "bt709",
               "-color_primaries", "bt709", "-color_range", "tv", "-c:a", "aac", str(mp4)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                for batch in frames.split(4):
                    if not torch.isfinite(batch).all():
                        raise ValueError("Nonfinite pixels")
                    proc.stdin.write(batch.mul(255).clamp_(0, 255).to(torch.uint8).contiguous().numpy().tobytes())
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
        os.link(mp4, dest)
        print(f"Published {n} source frames to {dest}", flush=True)


def decode(job):
    start = time.monotonic()
    sys.path.insert(0, os.getcwd())
    import torch
    from safetensors.torch import load_file
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE

    spec = json.loads((job / "job.json").read_text())
    torch.set_num_threads(3)
    if Path(spec["output"]).exists():
        raise FileExistsError(spec["output"])
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible NVIDIA decoder")
    free = torch.cuda.mem_get_info()[0] // 2**20
    required = spec.get("minimum_free_mib", 5700)
    if free < required:
        raise RuntimeError(f"Decoder has {free} MiB free, requires {required} MiB")
    print("Decode GPU", torch.cuda.get_device_name(), flush=True)
    data = load_file(job / "av.safetensors")
    with torch.inference_mode():
        with torch.device("meta"):
            audio = MiniMaxH3AudioVAE()
        audio.load_state_dict(load_file(spec["audio"]), assign=True)
        wave = audio.eval().cuda().decode(data["audio"].float().cuda()).cpu()
        wave /= (wave.std(dim=(1, 2), keepdim=True) * 5).clamp_min(1)
        if not torch.isfinite(wave).all():
            raise ValueError("Nonfinite audio")
        del audio
        torch.cuda.empty_cache()
        state = {k: v for k, v in load_file(spec["video"]).items()
                 if not k.startswith(("encoder.", "quant_conv."))}
        model = MiniMaxH3VideoVAE(encoder=False, num_layers=sum(k.endswith(".scale1") for k in state))
        model.load_state_dict(state, assign=True)
        model.eval().to(device="cuda", dtype=torch.float16)
        del state
        ready = time.monotonic()
        print(f"Loaded both VAEs and decoded audio in {ready-start:.2f}s", flush=True)
        frames = model.decode(data["video"].half().cuda())[0].movedim(0, -1)
        print(f"Decoded video in {time.monotonic()-ready:.2f}s, peak {torch.cuda.max_memory_allocated()//2**20} MiB", flush=True)
        del model
        torch.cuda.empty_cache()
        encode(spec, frames, wave)
        print(f"Job completed in {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    sys.argv = [sys.argv[0]]
    decode(directory)
