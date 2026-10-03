"""Run one TBDub job through the same client code the ComfyUI nodes use, without ComfyUI.

    python tools/run_e2e.py --config tbdub.runtimes.json --runtime ID --video SRC.mp4 --audio SPEECH.wav [options]
    python tools/run_e2e.py --config ... --runtime ID --video SRC.mp4 --preprocess

The audio file is read as ComfyUI's Load Audio would hand it over (float samples, channels x samples) - PCM 16/24/32
or IEEE-float WAV only, to keep this script dependency-free. Prints the job report (JSON)."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tbdub_comfy import client  # noqa: E402
from tbdub_comfy.config import load_runtimes  # noqa: E402


def read_wav(path: Path):
    import numpy as np

    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise SystemExit("not a WAV file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    tag, ch, sr, _bps, _block, bits = fmt
    if tag == 3 and bits == 32:
        x = np.frombuffer(raw, "<f4")
    elif tag == 1 and bits == 16:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 32:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise SystemExit(f"unsupported WAV format tag={tag} bits={bits}")
    return x.reshape(-1, ch).T.copy(), sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--face-mode", default="full_frame", choices=client.FACE_MODES)
    ap.add_argument("--memory-mode", choices=client.MEMORY_MODES)
    ap.add_argument("--decode-mode", default="official", choices=client.DECODE_MODES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--allow-pingpong", action="store_true")
    ap.add_argument("--multiple-faces", default="refuse", choices=client.MULTI_FACE)
    ap.add_argument("--fps-policy", default="resample_to_25", choices=client.FPS_POLICIES)
    ap.add_argument("--capture-latents", action="store_true")
    ap.add_argument("--cancel-after-clips", type=int, help="test: request cancel after this many clips")
    ap.add_argument("--timeout-s", type=float)
    o = ap.parse_args()
    rt = load_runtimes(Path(o.config))[o.runtime]
    t0 = time.time()
    state = {"clips": 0}

    def on_progress(done, total):
        state["clips"] = done
        print(f"progress {done}/{total}", file=sys.stderr, flush=True)

    def interrupted():
        return o.cancel_after_clips is not None and state["clips"] >= o.cancel_after_clips

    try:
        if o.preprocess:
            out = client.preprocess(
                rt,
                o.video,
                face_mode=o.face_mode,
                start_frame=o.start_frame,
                fps_policy=o.fps_policy,
                multiple_faces=o.multiple_faces,
                interrupted=interrupted,
                timeout_s=o.timeout_s,
            )
        else:
            wav, sr = read_wav(Path(o.audio))
            out = client.generate(
                rt,
                o.video,
                wav,
                sr,
                face_mode=o.face_mode,
                memory_mode=o.memory_mode,
                decode_mode=o.decode_mode,
                seed=o.seed,
                start_frame=o.start_frame,
                fps_policy=o.fps_policy,
                allow_pingpong=o.allow_pingpong,
                multiple_faces=o.multiple_faces,
                capture_latents=o.capture_latents,
                interrupted=interrupted,
                on_progress=on_progress,
                timeout_s=o.timeout_s,
            )
    except (client.RuntimeJobError, client.JobCancelled, client.JobTimeout, client.MemoryRefused, ValueError) as exc:
        print(json.dumps({"status": type(exc).__name__, "error": str(exc)[:3000], "wall_s": round(time.time() - t0, 2)}, indent=1))
        return 1
    rep = {"status": "ok", "job_dir": str(out.job_dir), "video": str(out.video), "wall_s": round(time.time() - t0, 2), "result": out.result}
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
