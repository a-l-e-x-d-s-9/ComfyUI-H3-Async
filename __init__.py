"""ComfyUI output nodes for joint MiniMax H3 video and audio latents."""
import concurrent.futures
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import torch
from safetensors.torch import save_file
import folder_paths
import nodes
from comfy.cli_args import args
import comfy.model_management as mm
from server import PromptServer

from .devices import AUTO, RENDER, cards, select

WEB_DIRECTORY = "./web"
WORKER = Path(__file__).with_name("worker.py").resolve()
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="H3-output")
LOCK = threading.Lock()
pending = None
VIDEO = "minimax_h3_video_vae_fp16.safetensors"
AUDIO = "minimax_h3_audio_vae_fp32.safetensors"
AUTO_VAE = "Auto (stock H3)"
RETRY = "Retry on render GPU"
TYPES = ("H3AsyncVideo", "H3AsyncSave")


def render_id():
    device = mm.get_torch_device()
    if device.type != "cuda" or torch.version.hip:
        raise RuntimeError("H3 Async requires an NVIDIA CUDA render GPU")
    return "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")


def output_path(prefix):
    base = Path(folder_paths.get_output_directory()).resolve()
    folder, name, *_ = folder_paths.get_save_image_path(prefix, str(base))
    folder = Path(folder).resolve()
    if not folder.is_relative_to(base) or not name or name in (".", ".."):
        raise ValueError("Choose a filename within the ComfyUI output directory")
    matcher = re.compile(re.escape(name) + r"_(\d+)\D*\..+")
    number = max((int(m[1]) for f in os.listdir(folder) if (m := matcher.fullmatch(f))), default=0) + 1
    return folder / f"{name}_{number:05}-audio.mp4"


def next_is_async():
    _, waiting = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    if not waiting:
        return False
    graph = min(waiting, key=lambda item: (item[0], item[1]))[2]
    return any(n["class_type"] in TYPES for n in graph.values())


def reserve(gpu):
    cls = nodes.NODE_CLASS_MAPPINGS.get("LocalVideoPrompt")
    if cls is None:
        return lambda: None
    acquire = getattr(cls, "reserve_decode_gpu", None)
    if not acquire:
        running, waiting = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        if not any(n["class_type"] == "LocalVideoPrompt" for item in (*running, *waiting)
                   for n in item[2].values()):
            return lambda: None
        raise RuntimeError("Update ComfyUI-Local-Video-Prompt for GPU coordination or disable that extension")
    return acquire(gpu)


class Job:
    def __init__(self, folder, dest, fallback, client, node, workflow, preview):
        self.folder = folder
        self.dest = dest
        self.fallback = fallback
        self.client = client
        self.node = str(node)
        self.workflow = workflow
        self.preview = preview
        self.started = time.monotonic()

    def notify(self, state, **data):
        if not self.client or not self.preview:
            return
        try:
            payload = dict(job=self.folder.name, node=self.node, workflow=self.workflow, state=state,
                           seconds=round(time.monotonic()-self.started, 1), **data)
            PromptServer.instance.send_sync("h3async.status", payload, self.client)
        except Exception:
            logging.warning("H3 async: preview notification unavailable", exc_info=True)

    def run(self, gpu, release):
        try:
            with (self.folder / "decode.log").open("a") as log:
                subprocess.run([sys.executable, str(WORKER), str(self.folder)], check=True, timeout=900,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                               cwd=Path(folder_paths.__file__).parent, stdout=log, stderr=subprocess.STDOUT)
        except Exception:
            logging.exception("H3 async: worker failed. Retained job at %s", self.folder)
            self.notify("waiting" if self.fallback else "failed")
            raise
        finally:
            release()
        logging.info("H3 async: saved %s in %.1fs", self.folder.name, time.monotonic()-self.started)
        relative = self.dest.relative_to(Path(folder_paths.get_output_directory()).resolve())
        self.notify("saved", filename=relative.name, subfolder="/".join(relative.parts[:-1]))
        shutil.rmtree(self.folder, ignore_errors=True)

    def synchronous(self, gpu):
        self.fallback = False
        self.notify("synchronous")
        mm.unload_all_models()
        mm.soft_empty_cache()
        self.run(gpu, reserve(gpu))


def drain():
    global pending
    if pending is None:
        return
    job, future = pending
    pending = None
    try:
        future.result()
    except Exception as exc:
        if not job.fallback:
            raise RuntimeError(f"H3 decode failed. See {job.folder}/decode.log") from exc
        logging.warning("H3 async: retrying on render GPU")
        try:
            job.synchronous(render_id())
        except Exception as error:
            job.notify("failed")
            raise RuntimeError(f"H3 retry failed. See {job.folder}/decode.log") from error


class H3AsyncSave:
    """Original V4–V6 input contract."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",),
                             "filename_prefix": ("STRING", {"forceInput": True}),
                             "decoder_gpu": ("INT", {"default": 0, "min": 0, "max": 31}),
                             "crf": ("INT", {"default": 20, "min": 0, "max": 51})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"}}

    DEPRECATED = True
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "video/MiniMax H3"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, samples, filename_prefix, decoder_gpu, crf, prompt=None, extra_pnginfo=None,
             unique_id=None, fallback=RETRY, video_vae=AUTO_VAE, audio_vae=AUTO_VAE, fps=24,
             preset="medium", save_metadata=True, minimum_free_mib=5700, preview=False,
             autoplay=True, loop=True, audio_mode="On hover", history=5):
        global pending
        with LOCK:
            drain()
            render = render_id()
            devices = cards()
            gpu = select(devices, render, decoder_gpu, fallback == RETRY)
            device = next(c for c in devices if c.uuid == gpu)
            video, audio = samples["samples"].unbind()
            if video.shape[:2] != (1, 24) or video.ndim != 5 or audio.shape[:3] != (1, 32, 2):
                raise ValueError("Expected one joint MiniMax H3 video and audio latent")
            dest = output_path(filename_prefix)
            info = extra_pnginfo or {}
            def vae(name, default):
                return folder_paths.get_full_path_or_raise("vae", default if name == AUTO_VAE else name)
            spec = dict(output=str(dest), crf=crf, video=vae(video_vae, VIDEO), audio=vae(audio_vae, AUDIO),
                        fps=fps, preset=preset, minimum_free_mib=minimum_free_mib,
                        metadata=dict(info, prompt=prompt) if save_metadata and not args.disable_metadata else {})
            root = Path(folder_paths.get_user_directory()) / "h3-async-jobs"
            root.mkdir(exist_ok=True, mode=0o700)
            folder = Path(tempfile.mkdtemp(dir=root, prefix="job-"))
            job = Job(folder, dest, fallback == RETRY, PromptServer.instance.client_id, unique_id,
                      (info.get("workflow") or {}).get("id"), preview)
            try:
                save_file(dict(video=video.detach().cpu().contiguous(), audio=audio.detach().cpu().contiguous()),
                          folder / "av.safetensors")
                (folder / "job.json").write_text(json.dumps(spec))
                logging.info("H3 async: %s -> %s on %s", folder.name, dest, device.label)
                if render == gpu:
                    job.synchronous(gpu)
                else:
                    release = reserve(gpu)
                    try:
                        job.notify("decoding", device=f"GPU {device.index} · {device.name}")
                        pending = job, POOL.submit(job.run, gpu, release)
                    except Exception:
                        release()
                        raise
            except Exception:
                job.notify("failed")
                logging.exception("H3 async: check job folder %s", folder)
                raise
            if not next_is_async():
                drain()
            return ()


class H3AsyncVideo(H3AsyncSave):
    DEPRECATED = False
    DESCRIPTION = ("Save one H3 clip as H.264 with stereo AAC. Auto uses a second NVIDIA GPU when available. "
                   "The render GPU is synchronous. Wait for the final saved notification before exiting.")

    @classmethod
    def INPUT_TYPES(cls):
        config = super().INPUT_TYPES()
        fields = config["required"]
        try:
            devices = cards()
            render = render_id()
            current = next((c.label for c in devices if c.uuid == render), "unknown")
            options = [c.label for c in devices if c.uuid != render]
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            options = []
            current = "unavailable — check CUDA and nvidia-smi"
        vaes = [AUTO_VAE] + [n for n in folder_paths.get_filename_list("vae") if n.endswith(".safetensors")]
        fields["decoder_gpu"] = ([AUTO, RENDER, *options], {
            "tooltip": f"Render device: {current}. Auto selects a different GPU with the most free memory."
        })
        fields.update(fallback=([RETRY, "Keep failed job"],),
                      video_vae=(vaes,), audio_vae=(vaes,),
                      fps=("INT", {"default": 24, "min": 1, "max": 120,
                                   "tooltip": "Resample the native 24 fps video without changing playback speed."}),
                      preset=(["medium", "fast", "veryfast", "slow"],),
                      save_metadata=("BOOLEAN", {"default": True}),
                      minimum_free_mib=("INT", {"default": 5700, "min": 0, "max": 131072, "step": 100}),
                      preview=("BOOLEAN", {"default": True}),
                      autoplay=("BOOLEAN", {"default": True}),
                      loop=("BOOLEAN", {"default": True}),
                      audio_mode=(["On hover", "Muted", "Controls"],),
                      history=("INT", {"default": 5, "min": 1, "max": 20}))
        return config


NODE_CLASS_MAPPINGS = {"H3AsyncSave": H3AsyncSave, "H3AsyncVideo": H3AsyncVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"H3AsyncSave": "H3 • Background decode and save (legacy)",
                              "H3AsyncVideo": "H3 • Async Decode & Save"}
