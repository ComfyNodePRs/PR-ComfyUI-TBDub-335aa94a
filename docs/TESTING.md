# Testing

## CPU tests (CI)

`tests/` runs without a GPU, model weights, upstream code or ffmpeg: a fake runtime
([tests/fake_runtime/fake_tbdub_job.py](../tests/fake_runtime/fake_tbdub_job.py)) validates each job with the real
runner's `load_job` and writes a real MP4 with PyAV. Covered: runtime registry validation, the memory rule and the
sustained-pressure stop, the stage predictions against the measured peaks, job-file validation by the runner, WAV
parsing, the official length arithmetic (floor/ceil, clips, ping-pong refusal, start frame), the safetensors reader
(P1) against `safetensors`, input limits, allowlisted environment and redaction, cancel / timeout / runtime failure /
memory refusal with real process trees (grandchildren included), and - against a real ComfyUI v0.38.0 checkout -
node registration from a renamed folder without heavy imports, validation of the shipped workflows, VIDEO + AUDIO ->
VIDEO with the new audio, and the interrupt path.

```powershell
$env:COMFYUI_PATH = "path\to\ComfyUI"   # a checkout at v0.38.0; tests marked comfy fail (not skip) without it
python -m pytest -q
```

GitHub Actions runs the same on Ubuntu and Windows (Python 3.12, CPU PyTorch) with `ruff check` and
`ruff format --check` ([.github/workflows/ci.yml](../.github/workflows/ci.yml)).

## Real-weight verification (v0.1.0, Windows 11, RTX 5090)

Every GPU stage ran under a guard (admission by the memory rule, its own Job Object, stop at >= 95 % commit for
5 s): [results/gpu_attempts.json](results/gpu_attempts.json) lists all attempts, including the ones that were refused,
failed or stopped.

1. **Weights** - checkpoint headers vs. the model classes built on the meta device: Student DiT 1245/1245 tensors,
   BF16, no missing/unexpected, audio projection input 4096 (so the upstream converter does not re-initialise it);
   VAE 196/196; HuBERT loaded with no missing/unexpected keys; prompt embedding with `weights_only=True`.
2. **Stream mode (P2)** - all 1241 DiT parameters disk-backed, the 4 checkpoint buffers loaded; the one DiT call that
   was compared (first clip, first step) was bit-identical to an independent block-by-block evaluation ([results/stream_mode_gates.json](results/stream_mode_gates.json)).
3. **Patched CLI reference vs. wrapper** - `tools/official_reference.py` runs the official `inference.py` `main()`,
   with the same run-time patches P1-P4 as the wrapper (layer-wise weight streaming and `decode_mode=frame_chunks`
   included); the wrapper ran the same inputs. Final latents and every pre-encode
   frame were identical (SHA-256) for: cropped 2 s (1 clip), cropped 4.1 s (2 clips, motion from latents,
   seeds 42/43) and full frame 1280x720 5.06 s (MediaPipe boxes, latents, 126 pasted frames)
   ([results/reference_parity.json](results/reference_parity.json)). This shows wrapper parity with that *patched*
   reference, not end-to-end parity with an unmodified upstream run. A run without any patch was not attempted (estimated not
   to fit the memory rule); one run with the original decoder (P1-P3 still applied, cropped 2 s) was stopped by the memory
   guard during the final decode ([MEMORY.md](MEMORY.md)).
4. **P4 vs. original decoder** - VAE-only, same seeded random latents, both decoders in one process: not
   bit-identical; max |diff| 0.018 / 0.023 / 0.031 on the clamped [-1, 1] output (about 2.2 / 3.0 / 4.0 levels on a
   0-255 scale before the uint8 conversion) at 256x256 (16x16 latents, T=3 and T=8) and 320x320 (20x20, T=8); mean
   0.0007-0.0008 (about 0.1 level). Not measured: uint8 differences, real-video latents, 512x512 (pending; the original
   decoder did not fit the memory budget) ([results/decode_memory_and_p4.json](results/decode_memory_and_p4.json)).
5. **ComfyUI** - a dedicated ComfyUI v0.38.0 on 127.0.0.1 (CPU torch): Load Video + Load Audio -> TBDub Runtime /
   Generate -> Save Video completed; the runtime's MP4 was byte-identical to the standalone run, whose frames equal the
   patched CLI reference of item 3. Also: Preprocess, Doctor light and deep, 30 fps -> 25 fps conversion, refusals (no face, two
   faces, 30 fps with `refuse`, ping-pong), cancel from ComfyUI (stopped at the next clip, tree gone), timeout during
   the final decode (tree ended after a 5 s grace), ComfyUI killed during a clip (runtime gone within ~5 s)
   ([results/comfyui_queue_tests.json](results/comfyui_queue_tests.json)).
6. **Output contract** - every job: exactly one H.264 and one AAC stream, floor(seconds x 25) frames, 25 fps, the
   decoded audio as long as the speech (+15-45 ms of AAC padding), the source audio absent.

Human review of the lip sync with sound is still pending (`HUMAN_AUDIO_REVIEW_PENDING`): the frames were checked
visually without listening.

## Reproducing the reference comparison

```powershell
# official script (patched only by tools/official_reference.py), cropped input
python tools\official_reference.py --upstream-dir D:\tbdub\TBDub --memory-mode stream --decode-mode frame_chunks --capture-dir ref -- `
  --video video.mp4 --audio speech.wav --checkpoint-dir D:\tbdub\checkpoints --inference-mode student --cropped-input --output-dir ref\out --seed 42
# the wrapper on the same input (same client code as the nodes)
python tools\run_e2e.py --config tbdub.runtimes.json --runtime windows-native --video video.mp4 --audio speech.wav --face-mode cropped --decode-mode frame_chunks --capture-latents
```

Pass the same float WAV to both (the client writes the AUDIO input as a 32-bit float WAV; `tools/run_e2e.py` does the
same), then compare `ref/final_latents.safetensors` with the job's `final_latents.safetensors` and the per-frame
hashes.
