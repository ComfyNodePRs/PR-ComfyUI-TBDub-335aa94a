"""Run the official TBDub command line (``inference.py`` of the pinned checkout) as the reference for the wrapper.

    <runtime python> tools/official_reference.py --upstream-dir DIR --memory-mode stream|resident \
        --capture-dir DIR -- <official inference.py arguments>

Everything after ``--`` goes unchanged to the official ``parse_args`` / ``main``. This script only:
- applies the run-time patches of runtime/tbdub_patches.py (P1 weight reader, P2 memory mode, P3 MediaPipe
  model path on Windows) - the same ones the wrapper uses, so the comparison isolates the wrapper;
- records the final latents (input of the single VAE decode) and a SHA-256 per output frame (the frames the
  official ``save_video_with_audio`` receives), plus timings and CUDA peaks, into ``--capture-dir``.
The official ``save_video_with_audio`` still writes the official MP4 (it calls ``ffmpeg`` by name, so put the
intended ffmpeg first on PATH and set IMAGEIO_FFMPEG_EXE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: official_reference.py [options] -- <inference.py arguments>")
    split = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-dir", required=True)
    ap.add_argument("--memory-mode", choices=("stream", "resident"), required=True)
    ap.add_argument("--capture-dir", required=True)
    ap.add_argument("--decode-mode", choices=("official", "frame_chunks"), default="official")
    ap.add_argument("--stop-before-decode", action="store_true", help="capture the final latents, then stop (no decode)")
    opts = ap.parse_args(argv[:split])
    official_argv = argv[split + 1 :]

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
    import tbdub_patches

    tbdub_patches.ensure_upstream_on_path(opts.upstream_dir)
    cap = Path(opts.capture_dir).resolve()
    cap.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    import inference
    import preprocessing_mediapipe
    import torch

    used = {"P1", "P3"} | ({"P2"} if opts.memory_mode == "stream" else set()) | ({"P4"} if opts.decode_mode == "frame_chunks" else set())
    record = {
        "official_argv": official_argv,
        "memory_mode": opts.memory_mode,
        "decode_mode": opts.decode_mode,
        "patches": {k: v for k, v in tbdub_patches.PATCHES.items() if k in used},
        "timings": {},
    }
    record["patched_modules"] = tbdub_patches.install_reader()
    tbdub_patches.install_mediapipe_worker(preprocessing_mediapipe)
    record["timings"]["import_s"] = round(time.perf_counter() - t0, 3)

    def build_pipeline(args):
        t = time.perf_counter()
        pipe, emb = tbdub_patches.build_pipeline(inference, args, opts.memory_mode)
        record["timings"]["build_pipeline_s"] = round(time.perf_counter() - t, 3)
        if opts.memory_mode == "stream":
            record["dit_weight_coverage"] = tbdub_patches.dit_weight_coverage(pipe.dit)
        if opts.decode_mode == "frame_chunks":
            record["decoder_convs_chunked"] = tbdub_patches.install_decoder_conv_chunks(pipe.vae, 1)
        decode = pipe.vae.decode

        def capture_decode(latents, *a, **k):
            from safetensors.torch import save_file

            lat = latents.detach().contiguous().cpu()
            save_file({"latents": lat}, str(cap / "final_latents.safetensors"))
            record["final_latents"] = {
                "shape": list(latents.shape),
                "dtype": str(latents.dtype),
                "sha256": hashlib.sha256(lat.view(torch.int16).numpy().tobytes()).hexdigest(),
            }
            record["cuda_before_decode"] = {
                "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            if opts.stop_before_decode:
                raise SystemExit(0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out = decode(latents, *a, **k)
            torch.cuda.synchronize()
            record["timings"]["final_decode_s"] = round(time.perf_counter() - t1, 3)
            torch.cuda.empty_cache()  # memory only, as in the wrapper: cached decoder blocks go back before the CPU stage
            return out

        pipe.vae.decode = capture_decode
        torch.cuda.reset_peak_memory_stats()
        return pipe, emb

    save = inference.save_video_with_audio

    def capture_save(output_video, sample_name, output_dir, audio_path=None, audio_start_idx=None):
        import numpy as np

        hashes = [hashlib.sha256(np.ascontiguousarray(np.array(f.convert("RGB"))).tobytes()).hexdigest() for f in output_video]
        record.setdefault("saved", {})[sample_name] = {
            "frames": len(output_video),
            "size": list(output_video[0].size) if output_video else None,
            "frames_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        }
        (cap / f"{sample_name}.frames_sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
        return save(output_video, sample_name, output_dir, audio_path=audio_path, audio_start_idx=audio_start_idx)

    inference.build_pipeline = build_pipeline
    inference.save_video_with_audio = capture_save
    sys.argv = ["inference.py", *official_argv]
    t = time.perf_counter()
    status = "ok"
    try:
        inference.main()
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised
        status = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["status"] = status
        record["timings"]["main_s"] = round(time.perf_counter() - t, 3)
        if torch.cuda.is_initialized():
            record["cuda"] = {"max_allocated_bytes": int(torch.cuda.max_memory_allocated()), "max_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        (cap / "reference_record.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
