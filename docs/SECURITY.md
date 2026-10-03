# Security

**This is process ownership, not a sandbox.** The runtime runs with the rights of the user who runs ComfyUI. Only
register runtimes whose code you trust (the pinned TBDub checkout and its dependencies).

## What a workflow can and cannot do

- A workflow can only *name* a runtime (`runtime_id`). The Python executable, the upstream checkout, the model folder,
  ffmpeg and ffprobe come from `tbdub.runtimes.json`, a file at the root of ComfyUI's user directory (or the file named
  by `COMFYUI_TBDUB_CONFIG`) that the ComfyUI web API does not write. Paths must be absolute, without `..`.
- Workflow inputs are data: a VIDEO, an AUDIO and a few bounded options (enumerations and integers, validated twice:
  by the client and again by the runtime). The video is copied byte for byte (or saved by ComfyUI) into a fresh job
  folder as `source<ext>`; the audio is written as a float WAV; sizes and durations are limited by the runtime config.
- No workflow value becomes part of a command line except as a file inside the job folder. Commands are argv lists;
  `shell=True`, `os.system`, `eval` and `exec` are not used.
- Nothing is downloaded or installed at run time (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, DiffSynth's downloader is
  never reached because every model is given by path).
- No pickle file from a workflow is read. The official preprocessing cache (pickle) is not used. The model files are
  loaded as safetensors, or with `torch.load(weights_only=True)` (prompt embedding, HuBERT `.bin`).

## The runtime process

- Windows: started suspended, assigned to a Job Object with KILL_ON_JOB_CLOSE, then resumed - every process it starts
  (the Python interpreter behind the venv launcher, the MediaPipe CPU worker, ffmpeg/ffprobe) belongs to the job. Cancel,
  timeout and the memory guard end exactly that tree; if ComfyUI exits or crashes, Windows closes the job handle and
  ends it. There are no PID or name based kills. Linux/macOS: a new process group, and the runtime stops when its stdin
  (held by ComfyUI) closes.
- Environment: an allowlist (system variables, a minimal PATH, temp/cache/home folders inside the job folder). Tokens
  and other credentials are not passed, and the runtime deletes any `*TOKEN*` / `*SECRET*` / `*PASSWORD*` /
  `*API_KEY*` variables before importing model code.
- The runtime checks the upstream files against the pinned commit (content hashes) and the model files (sizes; SHA-256
  in Doctor deep) before it loads anything.
- Only files inside the job folder are read back; `result.json` must belong to the job and the output's SHA-256 must
  match. Error messages shown in ComfyUI are shortened and redacted.

## Reporting

Please report security issues privately through GitHub's "Report a vulnerability" on this repository.
