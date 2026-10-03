"""Stand-in for runtime/tbdub_job.py in CPU tests (no GPU, no weights, no upstream code, no ffmpeg).

It validates the job with the real runner's ``load_job`` and ``wav_seconds``, then, depending on the last component
of ``upstream_dir`` (``.../ok``, ``.../fail``, ``.../hang``, ``.../slow``, ``.../memory``):
- ok:     writes progress events and a real MP4 (H.264 or MPEG-4 + AAC of driving.wav) with floor(seconds * 25) frames
          at the source size (full_frame) or 512x512 (cropped), plus result.json in the shape the client checks;
- fail:   reports a runtime failure (exit 3);
- hang:   starts a grandchild process, then waits until cancelled or killed;
- slow:   like ok, but one second per clip (timeout tests);
- memory: reports a memory-admission refusal (exit 5).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))
spec = importlib.util.spec_from_file_location("tbdub_job_real", REPO / "runtime" / "tbdub_job.py")
tj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tj)


def source_size(path: Path) -> tuple[int, int, int]:
    import av

    with av.open(str(path)) as c:
        v = c.streams.video[0]
        n = sum(1 for _ in c.decode(video=0))
        return v.codec_context.width, v.codec_context.height, n


def write_video(job_dir: Path, frames: int, w: int, h: int) -> None:
    import av
    import numpy as np

    out = job_dir / tj.OUTPUT
    with av.open(str(job_dir / tj.DRIVING)) as src:
        a_in = src.streams.audio[0]
        rate = a_in.codec_context.sample_rate
        channels = a_in.codec_context.channels
        layout = {1: "mono", 2: "stereo"}.get(channels, f"{channels}c")
        with av.open(str(out), "w") as c:
            try:
                vs = c.add_stream("libx264", rate=25)
            except Exception:  # noqa: BLE001 - wheels without x264
                vs = c.add_stream("mpeg4", rate=25)
            vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
            as_ = c.add_stream("aac", rate=rate, layout=layout)
            for i in range(frames):
                arr = np.full((h, w, 3), (i * 7) % 255, dtype=np.uint8)
                for p in vs.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)
            res = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            for fr in src.decode(audio=0):
                for f2 in res.resample(fr):
                    for p in as_.encode(f2):
                        c.mux(p)
            for f2 in res.resample(None):
                for p in as_.encode(f2):
                    c.mux(p)
            for p in as_.encode():
                c.mux(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-stdin", action="store_true")
    ap.add_argument("job")
    a = ap.parse_args()
    job_path = Path(a.job).resolve()
    job_dir = job_path.parent
    ev = tj.Events(job_dir / "events.jsonl")
    ev.emit("started", pid=os.getpid())
    try:
        job = tj.load_job(job_path)
    except (tj.JobError, OSError, ValueError) as exc:
        ev.emit("invalid_job", error=str(exc))
        return tj.EXIT_INVALID
    ctl = tj.Control(job_dir, a.watch_stdin)
    mode = Path(job["upstream_dir"]).name
    try:
        if mode == "fail":
            raise RuntimeError("simulated runtime failure (CUDA error)")
        if mode == "memory":
            raise tj.MemoryRefused("commit would reach about 99 GiB (simulated)")
        if mode == "hang":
            gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])  # noqa: S603
            (job_dir / "grandchild.pid").write_text(str(gc.pid), encoding="utf-8")
            ev.emit("progress", clip=1, clips=99)
            while True:
                ctl.check()
                time.sleep(0.1)
        w, h, n_src = source_size(job_dir / job["source"])
        if job["action"] == "preprocess":
            import shutil

            shutil.copyfile(job_dir / job["source"], job_dir / tj.PREVIEW)
            out = job_dir / tj.PREVIEW
            result = {
                "job_id": job["job_id"],
                "status": "ok",
                "output": tj.PREVIEW,
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "faces": {"mode": job["face_mode"], "frames": n_src, "frames_with_multiple_faces": 0},
                "fake_runtime": True,
            }
            tj._write_json(job_dir / "result.json", result)
            ev.emit("done")
            return tj.EXIT_OK
        seconds = tj.wav_seconds(job_dir / tj.DRIVING)
        if seconds > job["limits"]["max_seconds"]:
            raise tj.JobError(f"the driving audio is {seconds:.1f} s long; this runtime accepts up to {job['limits']['max_seconds']} s")
        frames = int(seconds * 25)
        clips = max(1, (frames + tj.STRIDE - 1) // tj.STRIDE)
        if frames > n_src - job["start_frame"] and not job["allow_pingpong"]:
            raise tj.JobError("the source is shorter than the speech (ping-pong refused)")
        for i in range(clips):
            ctl.check()
            ev.emit("progress", clip=i + 1, clips=clips)
            time.sleep(1.0 if mode == "slow" else 0.01)
        ow, oh = (w + w % 2, h + h % 2) if job["face_mode"] == "full_frame" else (512, 512)
        write_video(job_dir, frames, ow, oh)
        out = job_dir / tj.OUTPUT
        result = {
            "job_id": job["job_id"],
            "status": "ok",
            "output": tj.OUTPUT,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "plan": {"output_frames": frames, "clips": clips},
            "counts": {"clips": clips, "dit_calls": 2 * clips, "vae_decode_calls": 1, "hubert_feature_calls": 1},
            "verify": {"video": {"frames": frames, "width": ow, "height": oh, "fps": 25}, "audio": {"codec": "aac", "driving_seconds": round(seconds, 4)}},
            "memory_mode": job["memory_mode"],
            "decode_mode": job["decode_mode"],
            "fake_runtime": True,
        }
        tj._write_json(job_dir / "result.json", result)
        ev.emit("done")
        return tj.EXIT_OK
    except tj.Cancelled as exc:
        ev.emit("cancelled", reason=str(exc))
        return tj.EXIT_CANCELLED
    except tj.MemoryRefused as exc:
        ev.emit("failed", error_type="MemoryRefused", error=str(exc))
        return tj.EXIT_MEMORY
    except tj.JobError as exc:
        ev.emit("failed", error_type="JobError", error=str(exc))
        return tj.EXIT_INVALID
    except Exception as exc:  # noqa: BLE001
        ev.emit("failed", error_type=type(exc).__name__, error=str(exc))
        return tj.EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
