# Setup

ComfyUI-TBDub needs two things: this node in ComfyUI, and a **runtime** - a separate Python environment with the
TBDub checkout, the model files and ffmpeg. The runtime never shares ComfyUI's Python. The commands below are for
Windows PowerShell; on Linux use the same versions with your shell (Linux was not tested with real weights).

## 1. Runtime environment

Python 3.10 (MediaPipe 0.10.21 publishes wheels for 3.9-3.12; TBDub requires >= 3.10). Example with
[uv](https://github.com/astral-sh/uv); plain `python -m venv` works the same way.

```powershell
uv venv --python 3.10 D:\tbdub\venv
uv pip install --python D:\tbdub\venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0 torchvision==0.24.0
git clone https://github.com/TaoLiveAIGC/TBDub D:\tbdub\TBDub
git -C D:\tbdub\TBDub checkout 19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3
uv pip install --python D:\tbdub\venv\Scripts\python.exe -r D:\tbdub\TBDub\requirements.txt psutil
```

The exact package set that produced every result in this repository is
[runtime/requirements-runtime.lock.txt](../runtime/requirements-runtime.lock.txt). Check that only one OpenCV
package is installed (`opencv-contrib-python`) and that JAX is the CPU build (`jax`/`jaxlib` 0.6.2; MediaPipe
needs it, TBDub does not use it on the GPU). **TBDub Doctor** checks both.

The runtime checks the content of 38 upstream files against the pinned commit on every job
([runtime/upstream_manifest.json](../runtime/upstream_manifest.json)); a checkout with Windows line endings is fine
(hashes are computed with CRLF normalised to LF).

## 2. Model files

One folder (`models_dir`) laid out as the official `--checkpoint-dir`:

```
models_dir/
  config.json                    TaoLiveAIGC/TBDub   b1ac43698859d35bca475301834be9d6133472e2
  null_prompt_emb.pt             TaoLiveAIGC/TBDub   b1ac43698859d35bca475301834be9d6133472e2
  tbdub_student.safetensors      TaoLiveAIGC/TBDub   b1ac43698859d35bca475301834be9d6133472e2
  Wan2.2_VAE.safetensors         KlingTeam/X-Dub     c84e9612b7c1160f06ea609882e12efd83cacbbe
  hubert-large-ll60k/            facebook/hubert-large-ll60k  ff022d095678a2995f3c49bab18a96a9e553f782
    config.json, preprocessor_config.json, pytorch_model.bin
  face_landmarker.task           MediaPipe Face Landmarker (float16/1)
```

The Teacher checkpoint is not needed. With the Hugging Face CLI (no token needed; all three repositories are
public and ungated):

```powershell
$M = "D:\tbdub\checkpoints"
hf download TaoLiveAIGC/TBDub config.json null_prompt_emb.pt tbdub_student.safetensors --revision b1ac43698859d35bca475301834be9d6133472e2 --local-dir $M
hf download KlingTeam/X-Dub Wan2.2_VAE.safetensors --revision c84e9612b7c1160f06ea609882e12efd83cacbbe --local-dir $M
hf download facebook/hubert-large-ll60k config.json preprocessor_config.json pytorch_model.bin --revision ff022d095678a2995f3c49bab18a96a9e553f782 --local-dir $M\hubert-large-ll60k
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -OutFile $M\face_landmarker.task
```

Expected sizes and SHA-256 (LFS files: equal to the hash Hugging Face publishes; small files: computed here;
the landmarker: the hash printed in the TBDub README). **TBDub Doctor** with `deep` verifies all of them.

| file | bytes | sha256 |
| --- | ---: | --- |
| config.json | 1855 | 6d4cab684c9173ac024d0e5a26c05d555fc819521ddb43beae83e8c6efdf499e |
| null_prompt_emb.pt | 4195524 | 57d6955bbb65afb6f013189edc7db55dd4f55a9964d8d5fc2c77524147386cb1 |
| tbdub_student.safetensors | 12591523048 | 4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6 |
| Wan2.2_VAE.safetensors | 1409401152 | 0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996 |
| hubert-large-ll60k/config.json | 1600 | 52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16 |
| hubert-large-ll60k/preprocessor_config.json | 212 | a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335 |
| hubert-large-ll60k/pytorch_model.bin | 1261920069 | 45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0 |
| face_landmarker.task | 3758596 | 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff |

`pytorch_model.bin` is a PyTorch pickle file; transformers 5.1.0 loads it with `torch.load(weights_only=True)`.
`null_prompt_emb.pt` is loaded with `weights_only=True` by the official code. No other pickle file is read.

## 3. ffmpeg and ffprobe

Give the runtime explicit `ffmpeg` and `ffprobe` executables (any recent build). The runtime puts the ffmpeg
folder first on PATH for the upstream code, which calls `ffmpeg` by name, and sets `IMAGEIO_FFMPEG_EXE`.
Tested: the GyanD/codexffmpeg 8.1.2 "essentials" Windows build.

## 4. The node and the runtime registration

```powershell
git clone https://github.com/hiroki-abe-58/ComfyUI-TBDub ComfyUI\custom_nodes\ComfyUI-TBDub
Copy-Item ComfyUI\custom_nodes\ComfyUI-TBDub\examples\tbdub.runtimes.example.json ComfyUI\user\tbdub.runtimes.json
```

Edit `ComfyUI\user\tbdub.runtimes.json` (or point `COMFYUI_TBDUB_CONFIG` at another file). Keys:

| key | meaning |
| --- | --- |
| `python` | the runtime venv's python executable (absolute) |
| `upstream_dir` | the TBDub checkout at 19e18e4 |
| `models_dir` | the folder from step 2 |
| `ffmpeg`, `ffprobe` | absolute paths |
| `memory_mode` | `stream` (default) or `resident` - see [MEMORY.md](MEMORY.md) |
| `timeout_minutes` | per job (default 60) |
| `limits` | `max_seconds` (speech, default 20, max 120), `max_source_pixels` (default 1920x1080), `max_source_frames` (default 750), `max_source_bytes` (default 1 GiB) |
| `memory_guard` | overrides of the memory rule: `stop_commit_pct` (95), `stop_sustain_seconds` (5), `margin_gib` (2), `min_available_gib` (8), `enabled` |
| `env` | only `CUDA_VISIBLE_DEVICES`, `PYTORCH_CUDA_ALLOC_CONF` |
| `jobs_dir` | where job folders go (default `<ComfyUI temp>/tbdub`) |

Restart ComfyUI, add **TBDub Doctor**, pick the runtime and run it (first light, then `deep`).

## 5. First run

Load [workflows/api/tbdub_dub_video.json](../workflows/api/tbdub_dub_video.json) (drag the file onto ComfyUI), choose
a video and a speech file in Load Video / Load Audio, and queue. A good first test is a short (3-6 s) clip of one
person facing the camera. Job folders keep the inputs, `events.jsonl`, `result.json`, `mediapipe_report.json`,
logs and the output; delete them when you no longer need them.
