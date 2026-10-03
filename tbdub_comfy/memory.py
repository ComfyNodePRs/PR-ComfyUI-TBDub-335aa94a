"""Host memory snapshot, the TBDub stage budget and the start/stop guard for runtime jobs.

Windows: physical memory and the system commit charge from ``GetPerformanceInfo``. On the machine the
results were measured on, CUDA allocations counted against the commit charge almost 1:1, so a model load
can push commit toward its limit even when "free RAM" looks large. Linux: ``MemAvailable`` and
``Committed_AS`` / ``CommitLimit`` from /proc/meminfo (CommitLimit is only enforced with strict
overcommit). A value that cannot be measured is reported as unknown and never treated as "unlimited":
the guard then refuses to start, unless the administrator disabled it in the runtime config.

Start rule: commit_now + predicted_job_commit <= stop_level - margin, and available physical memory >=
``min_available_gib``. stop_level = ``stop_commit_pct`` of the commit limit. While a job runs, it is stopped
(its own process tree only) when commit stays at or above the stop level for ``stop_sustain_seconds``.
Nothing else on the machine is touched. The predictions are estimates from weight sizes and measurements on
one Windows RTX 5090 machine (see docs/MEMORY.md), not guarantees.
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from dataclasses import dataclass, field

GIB = 1024**3

DEFAULTS = {
    "enabled": True,
    "stop_commit_pct": 95.0,  # running job: stop when commit stays at or above this ...
    "stop_sustain_seconds": 5.0,  # ... for this long
    "margin_gib": 2.0,  # start only if the prediction stays this far below the stop level
    "min_available_gib": 8.0,  # ... and this much physical memory is available
}

# Stage budget (GiB of commit). Weight sizes come from the checkpoint headers (BF16 DiT 11.73, BF16 VAE 1.31, FP32
# HuBERT 1.18); the rest are measurements on the reference machine (Windows 11, RTX 5090, torch 2.9.0+cu128; see
# docs/MEMORY.md), rounded up. On Windows the CUDA caching allocator's *reserved* memory is what counts.
PROCESS_BASE_GIB = 3.4  # Python + torch/diffsynth/transformers imports + CUDA context (measured 3.3)
HUBERT_GIB = 1.18
VAE_GIB = 1.31
DIT_GIB = 11.73
STREAM_WORKSET_GIB = 0.5  # largest DiT unit read at a time + staging
DIT_ACTIVATION_GIB = 3.5  # one Student DiT call, single branch, 10,240 tokens (measured ~3.4 reserved)
VAE_ENCODE_GIB = 4.0  # 77-frame reference clip at 512x512 (measured 3.9)
# Final VAE decode: constant per latent frame (the decoder runs one latent frame at a time with a causal cache).
# VAE-only probes (reserved over the weights): official 3.3 GiB at 16x16 latents, 5.1 at 20x20 (-> ~13.2 at 32x32);
# frame_chunks (patch P4) 1.6 / 2.5 (-> ~6.4). In a full job (cropped, 77 decoded frames) the process went from 5.98 GiB
# after loading to a 14.48 GiB peak with P4, i.e. +8.5 GiB including the output buffers (+0.4); with the official decode it
# passed 20.5 GiB before the guard stopped it, i.e. at least +14.5 GiB.
# With the decoder's CUDA cache released after the decode (wrapper), two jobs fitted D = 7.39 GiB (cropped, 149 decoded
# frames, peak 13.68) and 7.50 GiB (full frame 1280x720, 149 decoded frames, peak 14.12); 7.7 keeps a small margin.
DECODE_GIB = {"official": 15.5, "frame_chunks": 7.7}
POST_PER_FRAME_GIB = 0.0145  # fitted from the 49- and 103-frame runs (0.77 GiB difference over 54 frames)
LOAD_TRANSIENT_GIB = 1.3  # HuBERT .bin is memory-mapped while it loads


def snapshot() -> dict:
    """{'measurable', 'source', 'total_gib', 'available_gib', 'commit_gib', 'commit_limit_gib', 'commit_pct', 't'}"""
    snap = {"measurable": False, "source": None, "t": time.monotonic()}
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class PI(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("CommitTotal", ctypes.c_size_t),
                    ("CommitLimit", ctypes.c_size_t),
                    ("CommitPeak", ctypes.c_size_t),
                    ("PhysicalTotal", ctypes.c_size_t),
                    ("PhysicalAvailable", ctypes.c_size_t),
                    ("SystemCache", ctypes.c_size_t),
                    ("KernelTotal", ctypes.c_size_t),
                    ("KernelPaged", ctypes.c_size_t),
                    ("KernelNonpaged", ctypes.c_size_t),
                    ("PageSize", ctypes.c_size_t),
                    ("HandleCount", wintypes.DWORD),
                    ("ProcessCount", wintypes.DWORD),
                    ("ThreadCount", wintypes.DWORD),
                ]

            pi = PI()
            pi.cb = ctypes.sizeof(pi)
            if ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(pi), pi.cb):
                ps = pi.PageSize
                snap.update(
                    source="GetPerformanceInfo",
                    total_gib=pi.PhysicalTotal * ps / GIB,
                    available_gib=pi.PhysicalAvailable * ps / GIB,
                    commit_gib=pi.CommitTotal * ps / GIB,
                    commit_limit_gib=pi.CommitLimit * ps / GIB,
                )
        elif os.path.exists("/proc/meminfo"):
            vals = {}
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    k, _, rest = line.partition(":")
                    vals[k] = int(rest.split()[0]) * 1024
            try:
                with open("/proc/sys/vm/overcommit_memory", encoding="ascii") as f:
                    strict = f.read().strip() == "2"
            except OSError:
                strict = False
            snap.update(
                source="/proc/meminfo",
                total_gib=vals["MemTotal"] / GIB,
                available_gib=vals["MemAvailable"] / GIB,
                commit_gib=vals["Committed_AS"] / GIB,
                commit_limit_gib=vals["CommitLimit"] / GIB,
                commit_enforced=strict,
            )
    except Exception:  # noqa: BLE001 - any failure means "unknown", never "unlimited"
        snap["source"] = None
    if snap.get("commit_limit_gib"):
        snap["commit_pct"] = 100.0 * snap["commit_gib"] / snap["commit_limit_gib"]
        snap["measurable"] = True
    snap.setdefault("commit_enforced", os.name == "nt")
    for k in ("total_gib", "available_gib", "commit_gib", "commit_limit_gib", "commit_pct"):
        if k in snap:
            snap[k] = round(snap[k], 2)
    return snap


def settings(cfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg or {})
    return out


def decoded_frames(output_frames: int, clip: int = 77, motion: int = 5) -> int:
    """Frames the single final VAE decode produces in Student mode (first-clip pre-roll included)."""
    stride = clip - motion
    clips = max(1, math.ceil(output_frames / stride))
    latent_frames = (clip - 1) // 4 + 1 + (clips - 1) * ((clip - 1) // 4 + 1 - 2)
    return (latent_frames - 1) * 4 + 1


def predict_job_gib(memory_mode: str, decode_mode: str, output_frames: int, src_width: int, src_height: int, src_frames: int, full_frame: bool) -> dict:
    """Predicted additional commit of one generate job (GiB), per stage; the maximum is used for admission."""
    if memory_mode not in ("stream", "resident"):
        raise ValueError("memory_mode must be stream or resident")
    if decode_mode not in DECODE_GIB:
        raise ValueError(f"decode_mode must be one of {sorted(DECODE_GIB)}")
    base = PROCESS_BASE_GIB + HUBERT_GIB + VAE_GIB
    late = PROCESS_BASE_GIB + VAE_GIB  # the wrapper releases HuBERT after the first clip (features are cached)
    dit_during_denoise = STREAM_WORKSET_GIB if memory_mode == "stream" else DIT_GIB
    dit_otherwise = 0.0 if memory_mode == "stream" else DIT_GIB  # stream: nothing of the DiT stays between calls
    f_dec = decoded_frames(output_frames)
    # After the decode (its cached CUDA blocks are released): decoded frames, the official colour correction's
    # float64 arrays, the encoder input - measured ~0.0145 GiB per output frame - plus, in full-frame mode, the blended
    # crops, the pasted full frames and the writer's arrays.
    post = output_frames * POST_PER_FRAME_GIB
    if full_frame:
        post += output_frames * (512 * 512 * 3 + 2 * src_width * src_height * 3) / GIB
    # Frames held by the generation process: the official sample keeps the source frames (full frame only) and the
    # 512x512 crops; in cropped mode both lists are the same 512x512 frames. The MediaPipe worker (a separate process
    # that also loads every frame) has exited before the GPU stages start.
    host = src_frames * ((src_width * src_height * 3 if full_frame else 0) + 512 * 512 * 3) / GIB
    decode_out = f_dec * 512 * 512 * 3 * 2 / GIB  # bf16 decoder output on the GPU
    stages = {
        "load": round(base + dit_otherwise + LOAD_TRANSIENT_GIB + host, 2),
        "denoise": round(base + dit_during_denoise + DIT_ACTIVATION_GIB + host, 2),
        "vae_encode": round(base + dit_otherwise + VAE_ENCODE_GIB + host, 2),
        "final_decode": round(late + dit_otherwise + DECODE_GIB[decode_mode] + decode_out + host, 2),
        "after_decode": round(late + dit_otherwise + decode_out + post + host + 0.3, 2),  # + ffmpeg encoder process
    }
    return {
        "memory_mode": memory_mode,
        "decode_mode": decode_mode,
        "decoded_frames": f_dec,
        "host_frames_gib": round(host, 2),
        "stages": stages,
        "peak_gib": max(stages.values()),
    }


def predict_preprocess_gib(src_width: int, src_height: int, src_frames: int) -> float:
    """CPU-only face preprocessing: the main process and the MediaPipe worker each hold all source frames."""
    return round(1.5 + (3 * src_frames * src_width * src_height * 3 + src_frames * 512 * 512 * 3) / GIB, 2)


def check_start(snap: dict, cfg: dict, predicted_gib: float) -> tuple[bool, str]:
    """May a job that adds about ``predicted_gib`` of commit start now?"""
    if not cfg["enabled"]:
        return True, "memory guard disabled by the runtime config"
    if not snap.get("measurable"):
        return False, "cannot measure host memory (commit charge unknown); refusing to start - set memory_guard.enabled=false only if you accept that"
    if snap["available_gib"] < cfg["min_available_gib"]:
        return False, f"only {snap['available_gib']:.1f} GiB of physical memory available (needs {cfg['min_available_gib']:.1f} GiB)"
    if not snap.get("commit_enforced"):
        return True, f"ok: available {snap['available_gib']:.1f} GiB (commit not enforced on this system)"
    stop_level = snap["commit_limit_gib"] * cfg["stop_commit_pct"] / 100.0
    allowed = stop_level - cfg["margin_gib"]
    projected = snap["commit_gib"] + predicted_gib
    if projected > allowed:
        return False, (
            f"commit would reach about {projected:.1f} GiB ({snap['commit_gib']:.1f} now + {predicted_gib:.1f} predicted) but must stay "
            f"<= {allowed:.1f} GiB ({cfg['stop_commit_pct']:.0f} % of {snap['commit_limit_gib']:.1f} GiB minus {cfg['margin_gib']:.1f} GiB margin); "
            f"about {projected - allowed:.1f} GiB more free commit is needed"
        )
    return True, f"ok: {snap['commit_gib']:.1f} + {predicted_gib:.1f} GiB <= {allowed:.1f} GiB; available {snap['available_gib']:.1f} GiB"


@dataclass
class SustainedPressure:
    """True once commit has stayed at/above ``stop_commit_pct`` (or memory was unmeasurable) for
    ``stop_sustain_seconds`` without interruption; any sample below the stop level restarts the timer."""

    cfg: dict
    since: float | None = None
    last: dict = field(default_factory=dict)
    peak_commit_gib: float = 0.0

    def update(self, snap: dict) -> bool:
        self.last = snap
        if snap.get("commit_gib"):
            self.peak_commit_gib = max(self.peak_commit_gib, snap["commit_gib"])
        if not self.cfg["enabled"]:
            return False
        now = snap.get("t", time.monotonic())
        if snap.get("measurable") and not snap.get("commit_enforced"):
            high = snap["available_gib"] < max(0.5, self.cfg["min_available_gib"] / 4)
        else:
            high = (not snap.get("measurable")) or snap["commit_pct"] >= self.cfg["stop_commit_pct"]
        if not high:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.cfg["stop_sustain_seconds"]
