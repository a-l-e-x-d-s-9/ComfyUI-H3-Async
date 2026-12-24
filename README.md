# ComfyUI-H3-Async

**Manager package** `comfyui-h3-async` · [License (MIT)](LICENSE)

Install FFmpeg and the H3 VAEs separately. For a Manager installation, only use the optional `--check` command below.

Decode MiniMax H3 video and stereo audio on a second NVIDIA GPU while ComfyUI
samples the next clip. The output node writes an H.264/AAC MP4 and updates
its inline player when the file is ready. You can use handwritten prompts.
The optional Local Video Prompt extension can share the decoder GPU.

## Requirements

- A CUDA build of PyTorch in ComfyUI, the built-in MiniMax H3 video and
  audio VAEs, and NVIDIA drivers with `nvidia-smi` on PATH.
- FFmpeg with libx264 and AAC on PATH. Use a local output filesystem
  supporting hard links. The worker publishes finished files atomically.
- H3 video and audio VAE weights in the ComfyUI VAE search path. Auto uses
  `minimax_h3_video_vae_fp16.safetensors` and
  `minimax_h3_audio_vae_fp32.safetensors`. Manual choices must use the same
  architectures and state dict layouts. This extension does not fetch models.
- A second GPU for overlap, or one GPU for synchronous output. The default
  5700 MiB free-memory check is an estimate for a 704 × 1056, 175-frame
  video. Larger inputs can need substantially more VRAM.
- Tested on Linux with two NVIDIA GPUs. The standalone code uses portable
  Python paths and subprocesses. Windows and other GPU configurations
  still need hardware testing. The optional LLM integration has its own
  platform requirements.

## Install

Run from this checkout with the same Python environment as ComfyUI. The
installer checks dependencies and copies the extension into custom_nodes.
Use `--link` for a development checkout. If the repository already lives at
`ComfyUI/custom_nodes/ComfyUI-H3-Async`, run just the check. Keep only
one installation. Restart ComfyUI after installing or updating.

```sh
/path/to/ComfyUI/venv/bin/python setup_h3.py /path/to/ComfyUI --check
/path/to/ComfyUI/venv/bin/python setup_h3.py /path/to/ComfyUI
```

On Windows, use the Python executable bundled with your ComfyUI installation.
For the portable layout an example dependency check is

```powershell
C:\ComfyUI_windows_portable\python_embeded\python.exe -s setup_h3.py C:\ComfyUI_windows_portable\ComfyUI --check
```

## Use

1. Load [the example workflow](examples/H3-Async.json) or add **H3 • Async
   Decode & Save** under video / MiniMax H3. In the example, choose a
   local image and select your installed H3 diffusion model, text encoder
   and VAE files. Adjust sampler settings to your checkpoint. The example
   uses standard attention, which may need more VRAM than a sparse workflow.
2. Connect the joint video/audio latent from the sampler to **samples** and
   a string such as `video/H3` to **filename_prefix**. The node handles
   one clip per prompt. Remove any duplicate decode/save branch.
3. Leave **decoder_gpu** on Auto for a portable workflow. It selects the
   secondary GPU reporting the most free VRAM, using physical NVIDIA indices
   and resolving the selected device by UUID. Only use this on machines
   whose visible devices you control. For shared machines select an explicit
   secondary device. A stale selection can require reselection after moving
   a workflow. The render device appears in the selector tooltip.
4. Keep normal ComfyUI concurrency at one. Queue at least two prompts.
   One job can decode in the background. The next output waits for that
   job if needed. The final job waits for its own MP4. A single clip gets
   no overlap benefit. Older H3AsyncSave graphs keep the integer GPU input.

### Output and preview

The default is 24 fps, CRF 20 and the medium x264 preset. Other output
frame rates drop or repeat frames while preserving duration and the original
audio clock. The metadata switch embeds the prompt and workflow unless
ComfyUI disables metadata. These can contain private text, image paths
and settings. Disable it before sharing sensitive renders.

The player streams the completed MP4 through ComfyUI. Preview status is sent
to the submitting browser session. Keep the graph open. History holds 1–20
file references in memory only. The previous clip stays visible during the
next decode. Use the native player for seek, pause and fullscreen. Choose
**On hover** for muted autoplay with sound while the pointer is over
the video. A browser may require clicking the page first. **Controls**
leaves audio to the player. **Muted** keeps it silent. Disable **preview**
to skip events. API users without a browser can watch for `H3 async: saved`
in the console. The early ComfyUI success status can precede the actual save.

### Prompt generation

If you use ComfyUI-Local-Video-Prompt, install a version providing
`LocalVideoPrompt.reserve_decode_gpu`. Select the same secondary device in
its prefetch profile. The decoder requests priority and waits for any
in-flight prompt to finish. Cached prompts stay readable. New inference on
that GPU waits until the worker releases it. No LLM is required.

## Recovery

Clearing the queue does not cancel a submitted decode. Let the last save
finish before closing ComfyUI. Failed jobs remain under
`ComfyUI/user/h3-async-jobs/job-*` with local paths, latents and possibly
private metadata. Keep that directory private. With the default fallback,
a failed secondary decode gets one synchronous retry at the next output
or final wait. ComfyUI unloads models first. With **Keep failed job**
the failure surfaces at that wait. If the queue was cleared, inspect the
retained job before starting more work.

With ComfyUI stopped, inspect a trusted local job and choose an idle GPU
using the physical index shown by nvidia-smi. Run the first command to
review the destination. The second performs recovery. Never run a job from
an untrusted source. Recovery leaves the job directory for inspection.

```sh
python recover.py /path/to/ComfyUI /path/to/job-abc --gpu 0
python recover.py /path/to/ComfyUI /path/to/job-abc --gpu 0 --run
```

Run local regression tests with `python -m unittest discover -s tests` in
the ComfyUI environment. FFprobe is required for media tests.
