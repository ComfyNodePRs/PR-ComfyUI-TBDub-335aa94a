"""Create, run, cancel and collect TBDub runtime jobs from the ComfyUI process.

Process-control design adapted from ComfyUI-LeapTalk (same author, Apache-2.0). Rules (see docs/SECURITY.md):

- The command line is an argv list built only from the administrator's runtime config and this package's own
  runtime scripts; never ``shell=True``.
- The workflow contributes data only (a video, an audio clip and a few bounded options). They are written into a
  fresh job directory (``source<ext>``, ``driving.wav``, a schema-checked ``job.json``).
- The runtime process gets an allowlisted environment: no tokens, nothing else from ComfyUI's environment; its
  temp, cache and home directories are inside the job directory.
- stdout/stderr go to files in the job directory; progress is read from ``events.jsonl``.
- Memory: a job starts only if the predicted commit fits under the stop level minus a margin (tbdub_comfy.memory);
  while it runs, sustained commit at or above the stop level ends *this job's* process tree. Nothing else is touched.
- Cancel/timeout first ask the runner to stop between clips (``CANCEL`` file), then end the whole process tree
  (``process.ProcessTree``). Only paths inside the job directory are read back.

This isolates *configuration and arguments*; it is not a sandbox.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import memory
from .config import Runtime
from .process import IS_WINDOWS, ProcessTree

PACKAGE_DIR = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PACKAGE_DIR / "runtime"
JOB_SCRIPT = "tbdub_job.py"
DOCTOR_SCRIPT = "tbdub_doctor.py"
RUNTIME_SCRIPTS = {name: RUNTIME_DIR / name for name in (JOB_SCRIPT, DOCTOR_SCRIPT)}
FACE_MODES = ("full_frame", "cropped")
MEMORY_MODES = ("stream", "resident")
DECODE_MODES = ("official", "frame_chunks")
FPS_POLICIES = ("resample_to_25", "refuse")
MULTI_FACE = ("refuse", "highest_score")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
DRIVING = "driving.wav"
OUTPUT = "output.mp4"
PREVIEW = "crop_preview.mp4"
MIN_AUDIO_SECONDS = 0.2
MAX_RESULT_BYTES = 8 * 1024 * 1024
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,80}")
SECRET_RE = re.compile(r"(TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY|CREDENTIAL)", re.I)
EXIT_MESSAGES = {2: "invalid job or input", 3: "runtime failure", 4: "cancelled", 5: "memory admission refused"}


class RuntimeJobError(RuntimeError):
    """The runtime reported an error (invalid input, runtime failure, missing files...)."""


class JobCancelled(RuntimeError):
    pass


class JobTimeout(RuntimeError):
    pass


class MemoryRefused(RuntimeError):
    """The memory guard refused to start the job, or stopped it under sustained pressure."""


@dataclass
class JobOutcome:
    job_dir: Path
    result: dict
    video: Path


# --------------------------------------------------------------------------- inputs


def save_wav_float32(waveform, sample_rate: int, path: Path, max_seconds: int) -> dict:
    """Write a channels x samples float array as an IEEE-float WAV, unchanged (no resampling, no mixdown).

    The runtime decodes it to 16 kHz mono for HuBERT exactly like the official script (ffmpeg) and muxes this file,
    whole, into the output."""
    import numpy as np

    a = np.asarray(waveform, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("audio must be channels x samples")
    channels, samples = a.shape
    if not 1 <= channels <= 8:
        raise ValueError(f"audio has {channels} channels; 1 to 8 are supported")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 192000:
        raise ValueError("audio sample rate must be an integer between 8000 and 192000 Hz")
    if samples == 0:
        raise ValueError("the audio is empty")
    seconds = samples / sample_rate
    if seconds < MIN_AUDIO_SECONDS:
        raise ValueError(f"the audio is {seconds:.2f} s long; at least {MIN_AUDIO_SECONDS} s is needed")
    if seconds > max_seconds:
        raise ValueError(f"the audio is {seconds:.1f} s long; this runtime accepts up to {max_seconds} s (it is not cut silently)")
    if not np.isfinite(a).all():
        raise ValueError("the audio contains NaN or Inf samples")
    data = np.ascontiguousarray(a.T).astype("<f4").tobytes()
    block = channels * 4
    fmt = struct.pack("<HHIIHHH", 3, channels, sample_rate, sample_rate * block, block, 32, 0)  # WAVE_FORMAT_IEEE_FLOAT
    fact = struct.pack("<I", samples)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<I", 4) + fact + b"data" + struct.pack("<I", len(data)) + data
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    peak = float(np.abs(a).max())
    return {"sample_rate": sample_rate, "channels": channels, "samples": samples, "seconds": round(seconds, 4), "peak": round(peak, 5), "silent": peak < 1e-4}


def materialize_video(video, job_dir: Path, max_bytes: int) -> tuple[str, dict]:
    """Put the source video into the job directory as ``source<ext>`` (bounded size) and say how.

    ``video`` is a file path or a ComfyUI VIDEO object. A VIDEO backed by a file (Load Video) is copied byte for byte;
    a VIDEO backed by bytes is written as is; anything else is saved with the VIDEO's own ``save_to`` (H.264 MP4)."""
    src_path = None
    if isinstance(video, (str, os.PathLike)):
        src_path = Path(video)
    else:
        get = getattr(video, "get_stream_source", None)
        source = get() if get else None
        if isinstance(source, (str, os.PathLike)):
            src_path = Path(source)
        elif source is not None and hasattr(source, "getbuffer"):
            buf = source.getbuffer()
            if len(buf) > max_bytes:
                raise ValueError(f"the video is {len(buf)} bytes; this runtime accepts up to {max_bytes}")
            name = "source.mp4"
            (job_dir / name).write_bytes(bytes(buf))
            return name, {"materialized": "bytes", "bytes": len(buf)}
    if src_path is not None:
        if not src_path.is_file():
            raise ValueError("the video file does not exist")
        size = src_path.stat().st_size
        if size > max_bytes:
            raise ValueError(f"the video is {size} bytes; this runtime accepts up to {max_bytes} (it is not cut silently)")
        ext = src_path.suffix.lower() if src_path.suffix.lower() in VIDEO_EXTS else ".mp4"
        name = f"source{ext}"
        shutil.copyfile(src_path, job_dir / name)
        return name, {"materialized": "file copy", "bytes": size, "original_name": src_path.name[:120]}
    save_to = getattr(video, "save_to", None)
    if save_to is None:
        raise ValueError("connect a VIDEO (for example Load Video)")
    from comfy_api.latest import Types

    name = "source.mp4"
    save_to(str(job_dir / name), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    size = (job_dir / name).stat().st_size
    if size > max_bytes:
        raise ValueError(f"the video is {size} bytes; this runtime accepts up to {max_bytes}")
    return name, {"materialized": "VIDEO.save_to (H.264 re-encode by ComfyUI)", "bytes": size}


def probe_source(rt: Runtime, path: Path) -> dict:
    """Width, height and frame count of the source (ffprobe from the runtime config), for the memory admission."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0
    argv = [
        rt.ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=width,height,nb_read_packets,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    r = subprocess.run(argv, capture_output=True, timeout=300, creationflags=flags)  # noqa: S603 - argv list from the admin config
    if r.returncode != 0:
        raise RuntimeJobError(f"ffprobe could not read the video: {r.stderr.decode('utf-8', 'replace')[-500:]}")
    s = (json.loads(r.stdout.decode("utf-8")).get("streams") or [{}])[0]
    w, h, n = int(s.get("width") or 0), int(s.get("height") or 0), int(s.get("nb_read_packets") or 0)
    if not (w and h and n):
        raise RuntimeJobError("the video has no readable video stream")
    return {"width": w, "height": h, "frames": n, "avg_frame_rate": s.get("avg_frame_rate")}


# --------------------------------------------------------------------------- jobs


def jobs_root(rt: Runtime) -> Path:
    if rt.jobs_dir:
        root = Path(rt.jobs_dir)
    else:
        import folder_paths

        root = Path(folder_paths.get_temp_directory()) / "tbdub"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def new_job_dir(rt: Runtime, kind: str = "job") -> tuple[str, Path]:
    job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}"
    assert _JOB_ID_RE.fullmatch(job_id)
    root = jobs_root(rt)
    job_dir = (root / job_id).resolve()
    if job_dir.parent != root:
        raise RuntimeJobError("job directory escaped the jobs root")
    job_dir.mkdir(parents=False, exist_ok=False)
    return job_id, job_dir


def make_job(
    rt: Runtime,
    job_id: str,
    source: str,
    *,
    action: str,
    face_mode: str,
    memory_mode: str | None = None,
    decode_mode: str = "official",
    seed: int = 42,
    start_frame: int = 0,
    fps_policy: str = "resample_to_25",
    allow_pingpong: bool = False,
    multiple_faces: str = "refuse",
    capture_latents: bool = False,
    video_crf: int = 10,
) -> dict:
    if action not in ("generate", "preprocess"):
        raise ValueError("action must be generate or preprocess")
    if face_mode not in FACE_MODES:
        raise ValueError(f"face_mode must be one of {FACE_MODES}")
    memory_mode = memory_mode or rt.memory_mode
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {MEMORY_MODES}")
    if decode_mode not in DECODE_MODES:
        raise ValueError(f"decode_mode must be one of {DECODE_MODES}")
    if fps_policy not in FPS_POLICIES:
        raise ValueError(f"fps_policy must be one of {FPS_POLICIES}")
    if multiple_faces not in MULTI_FACE:
        raise ValueError(f"multiple_faces must be one of {MULTI_FACE}")
    for name, v, hi in (("seed", seed, 2**31 - 1), ("start_frame", start_frame, 100000), ("video_crf", video_crf, 40)):
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= hi:
            raise ValueError(f"{name} must be an integer in [0, {hi}]")
    return {
        "schema_version": 1,
        "job_id": job_id,
        "action": action,
        "upstream_dir": rt.upstream_dir,
        "models_dir": rt.models_dir,
        "ffmpeg": rt.ffmpeg,
        "ffprobe": rt.ffprobe,
        "env": dict(rt.env),
        "source": source,
        "face_mode": face_mode,
        "memory_mode": memory_mode,
        "decode_mode": decode_mode,
        "seed": seed,
        "start_frame": start_frame,
        "fps_policy": fps_policy,
        "allow_pingpong": bool(allow_pingpong),
        "multiple_faces": multiple_faces,
        "video_crf": video_crf,
        "limits": dict(rt.limits),
        "memory_guard": dict(rt.memory_guard),
        "capture_latents": bool(capture_latents),
    }


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def child_env(job_dir: Path, python: str) -> dict[str, str]:
    """Allowlisted environment for the runtime process: nothing secret; temp, caches and home inside the job."""
    tmp = job_dir / "tmp"
    home = tmp / "home"
    home.mkdir(parents=True, exist_ok=True)
    if IS_WINDOWS:
        src = {k.upper(): v for k, v in os.environ.items()}
        env = {
            k: src[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS") if k in src
        }
        sysroot = env.get("SYSTEMROOT", r"C:\Windows")
        env["PATH"] = os.pathsep.join([str(Path(python).parent), sysroot + r"\System32", sysroot])
        env["USERPROFILE"] = str(home)
    else:
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "USER", "LOGNAME") if k in os.environ}
        env.setdefault("PATH", "/usr/bin:/bin")
    env.update(
        HOME=str(home),
        TEMP=str(tmp),
        TMP=str(tmp),
        TMPDIR=str(tmp),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    assert not any(SECRET_RE.search(k) for k in env)
    return env


def read_events(path: Path, offset: int) -> tuple[list[dict], int]:
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    events = []
    for line in data[: end + 1].splitlines():
        try:
            ev = json.loads(line.decode("utf-8"))
            if isinstance(ev, dict):
                events.append(ev)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return events, offset + end + 1


_REDACT = [
    (re.compile(r"(?i)(token|secret|password|api[_-]?key)\s*[=:]\s*\S+"), r"\1=<redacted>"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "<redacted>"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "<redacted>"),
]


def redact(text: str) -> str:
    for rx, rep in _REDACT:
        text = rx.sub(rep, text)
    home = os.path.expanduser("~")
    if home and len(home) > 3:
        text = text.replace(home, "~")
    return text


def error_from_events(job_dir: Path) -> str:
    events, _ = read_events(job_dir / "events.jsonl", 0)
    for ev in reversed(events):
        if ev.get("event") in ("failed", "invalid_job"):
            return redact(f"{ev.get('error_type', ev['event'])}: {ev.get('error', '')}"[:2000])
    try:
        tail = (job_dir / "stderr.log").read_bytes()[-1500:].decode("utf-8", "replace")
    except OSError:
        tail = ""
    return redact(f"runtime exited without a result; stderr tail:\n{tail}")


def stop_tree(tree: ProcessTree, job_dir: Path, grace_s: float = 15.0) -> dict:
    """Ask the runner to stop between clips, then end the whole tree."""
    t = time.monotonic()
    try:
        (job_dir / "CANCEL").write_text("cancel\n", encoding="utf-8")
    except OSError:
        pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and tree.poll() is None:
        time.sleep(0.1)
    graceful = tree.poll() is not None
    report = tree.terminate()
    report.update(graceful=graceful, seconds=round(time.monotonic() - t, 2))
    try:
        _write_json(job_dir / "stop_report.json", report)
    except OSError:
        pass
    return report


def run_process(
    rt: Runtime,
    script: str,
    job_dir: Path,
    request_name: str,
    *,
    timeout_s: float,
    interrupted: Callable[[], bool] = lambda: False,
    on_event: Callable[[dict], None] | None = None,
    poll_s: float = 0.5,
    guard: bool = True,
) -> tuple[int, dict]:
    """Run one runtime script on ``job_dir/request_name``. Returns (exit code, process info)."""
    argv = [rt.python, str(RUNTIME_SCRIPTS[script])]
    if not IS_WINDOWS:
        argv.append("--watch-stdin")  # Windows: the job object ends the tree when ComfyUI goes away
    argv.append(str(job_dir / request_name))
    cfg = memory.settings(rt.memory_guard)
    pressure = memory.SustainedPressure(cfg)
    t0 = time.monotonic()
    tree = ProcessTree(argv, cwd=job_dir, env=child_env(job_dir, rt.python), stdout=job_dir / "stdout.log", stderr=job_dir / "stderr.log")
    deadline = time.monotonic() + timeout_s
    offset = 0
    info: dict = {"pid": tree.pid}
    try:
        while True:
            events, offset = read_events(job_dir / "events.jsonl", offset)
            if on_event:
                for ev in events:
                    on_event(ev)
            code = tree.poll()
            if code is not None:
                events, offset = read_events(job_dir / "events.jsonl", offset)
                if on_event:
                    for ev in events:
                        on_event(ev)
                left = tree.active_processes()
                if left > 0:  # nothing of a finished job may linger (e.g. a stuck encoder)
                    info["leftover_terminated"] = tree.terminate()
                info["wall_seconds"] = round(time.monotonic() - t0, 3)
                info["peak_system_commit_gib"] = pressure.peak_commit_gib
                return code, info
            if guard and pressure.update(memory.snapshot()):
                info["stop"] = stop_tree(tree, job_dir, grace_s=0.0)
                last = pressure.last
                raise MemoryRefused(
                    f"stopped this TBDub job: system commit stayed at {last.get('commit_pct', 0):.1f} % (>= {cfg['stop_commit_pct']:.0f} %) "
                    f"for {cfg['stop_sustain_seconds']:.0f} s"
                )
            if interrupted():
                info["stop"] = stop_tree(tree, job_dir)
                raise JobCancelled("cancelled by the user")
            if time.monotonic() > deadline:
                info["stop"] = stop_tree(tree, job_dir, grace_s=5.0)
                raise JobTimeout(f"runtime job exceeded {timeout_s:.0f} s")
            time.sleep(poll_s)
    except (JobCancelled, JobTimeout, MemoryRefused):
        raise
    except BaseException:
        stop_tree(tree, job_dir, grace_s=5.0)
        raise
    finally:
        tree.close()
        info["job_peak_private_bytes"] = tree.peak_job_memory


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_result(job_dir: Path, job: dict, expected_output: str) -> JobOutcome:
    path = job_dir / "result.json"
    if not path.is_file() or path.stat().st_size > MAX_RESULT_BYTES:
        raise RuntimeJobError("runtime finished without a valid result.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("job_id") != job["job_id"] or result.get("status") != "ok":
        raise RuntimeJobError("result.json does not belong to this job")
    if result.get("output") != expected_output:
        raise RuntimeJobError(f"unexpected output name in result.json: {result.get('output')!r}")
    video = (job_dir / expected_output).resolve()
    if video.parent != job_dir.resolve() or not video.is_file():
        raise RuntimeJobError("output video missing")
    if _sha256(video) != result.get("sha256"):
        raise RuntimeJobError("output video does not match its recorded sha256")
    if job["action"] == "generate":
        v = (result.get("verify") or {}).get("video") or {}
        plan = result.get("plan") or {}
        if v.get("frames") != plan.get("output_frames") or (result.get("verify") or {}).get("audio", {}).get("codec") != "aac":
            raise RuntimeJobError("result.json does not describe a verified output video")
    return JobOutcome(job_dir=job_dir, result=result, video=video)


def _admit(rt: Runtime, job: dict, src: dict, audio_seconds: float | None) -> dict:
    cfg = memory.settings(rt.memory_guard)
    snap = memory.snapshot()
    if job["action"] == "preprocess":
        pred = {"peak_gib": memory.predict_preprocess_gib(src["width"], src["height"], src["frames"])}
    else:
        frames = int((audio_seconds or 0) * 25)
        pred = memory.predict_job_gib(
            job["memory_mode"], job["decode_mode"], frames, src["width"], src["height"], src["frames"], job["face_mode"] == "full_frame"
        )
    ok, why = memory.check_start(snap, cfg, pred["peak_gib"])
    if not ok:
        raise MemoryRefused(f"TBDub job not started: {why}")
    return {"prediction": pred, "decision": why, "commit_gib": snap.get("commit_gib")}


def _run_job(rt: Runtime, job: dict, job_dir: Path, expected_output: str, interrupted, on_event, timeout_s) -> tuple[JobOutcome, dict]:
    code, info = run_process(rt, JOB_SCRIPT, job_dir, "job.json", timeout_s=timeout_s or rt.timeout_minutes * 60, interrupted=interrupted, on_event=on_event)
    if code == 4:
        raise JobCancelled("the runtime job was cancelled")
    if code == 5:
        raise MemoryRefused(error_from_events(job_dir))
    if code != 0:
        raise RuntimeJobError(f"runtime job failed ({EXIT_MESSAGES.get(code, f'exit {code}')}): {error_from_events(job_dir)}")
    return load_result(job_dir, job, expected_output), info


def generate(
    rt: Runtime,
    video,
    waveform,
    sample_rate: int,
    *,
    face_mode: str = "full_frame",
    memory_mode: str | None = None,
    decode_mode: str = "official",
    seed: int = 42,
    start_frame: int = 0,
    fps_policy: str = "resample_to_25",
    allow_pingpong: bool = False,
    multiple_faces: str = "refuse",
    capture_latents: bool = False,
    interrupted: Callable[[], bool] = lambda: False,
    on_progress: Callable[[int, int], None] | None = None,
    timeout_s: float | None = None,
) -> JobOutcome:
    """video: a file path or a ComfyUI VIDEO; waveform: channels x samples float32 at ``sample_rate`` (the new speech)."""
    t0 = time.monotonic()
    job_id, job_dir = new_job_dir(rt, "job")
    source, video_info = materialize_video(video, job_dir, rt.limits["max_source_bytes"])
    audio_info = save_wav_float32(waveform, sample_rate, job_dir / DRIVING, rt.limits["max_seconds"])
    job = make_job(
        rt,
        job_id,
        source,
        action="generate",
        face_mode=face_mode,
        memory_mode=memory_mode,
        decode_mode=decode_mode,
        seed=seed,
        start_frame=start_frame,
        fps_policy=fps_policy,
        allow_pingpong=allow_pingpong,
        multiple_faces=multiple_faces,
        capture_latents=capture_latents,
    )
    src = probe_source(rt, job_dir / source)
    admission = _admit(rt, job, src, audio_info["seconds"])
    _write_json(job_dir / "job.json", job)

    def on_event(ev: dict) -> None:
        if on_progress and ev.get("event") == "progress":
            on_progress(int(ev.get("clip", 0)), int(ev.get("clips", 1)))

    outcome, info = _run_job(rt, job, job_dir, OUTPUT, interrupted, on_event, timeout_s)
    info["host_wall_s"] = round(time.monotonic() - t0, 3)
    outcome.result["host"] = {
        "video": video_info,
        "audio": audio_info,
        "admission": admission,
        "process": info,
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }
    return outcome


def preprocess(
    rt: Runtime,
    video,
    *,
    face_mode: str = "full_frame",
    start_frame: int = 0,
    fps_policy: str = "resample_to_25",
    multiple_faces: str = "refuse",
    interrupted: Callable[[], bool] = lambda: False,
    timeout_s: float | None = None,
) -> JobOutcome:
    """CPU-only face preprocessing preview: the 512x512 crops the model would see (no audio, no GPU)."""
    t0 = time.monotonic()
    job_id, job_dir = new_job_dir(rt, "pre")
    source, video_info = materialize_video(video, job_dir, rt.limits["max_source_bytes"])
    job = make_job(rt, job_id, source, action="preprocess", face_mode=face_mode, start_frame=start_frame, fps_policy=fps_policy, multiple_faces=multiple_faces)
    src = probe_source(rt, job_dir / source)
    admission = _admit(rt, job, src, None)
    _write_json(job_dir / "job.json", job)
    outcome, info = _run_job(rt, job, job_dir, PREVIEW, interrupted, None, timeout_s)
    info["host_wall_s"] = round(time.monotonic() - t0, 3)
    outcome.result["host"] = {"video": video_info, "admission": admission, "process": info}
    return outcome


def doctor(rt: Runtime, *, deep: bool, interrupted: Callable[[], bool] = lambda: False) -> dict:
    job_id, job_dir = new_job_dir(rt, "doctor")
    req = {
        "schema_version": 1,
        "job_id": job_id,
        "upstream_dir": rt.upstream_dir,
        "models_dir": rt.models_dir,
        "ffmpeg": rt.ffmpeg,
        "ffprobe": rt.ffprobe,
        "env": dict(rt.env),
        "deep": bool(deep),
    }
    if deep:
        cfg = memory.settings(rt.memory_guard)
        ok, why = memory.check_start(memory.snapshot(), cfg, memory.PROCESS_BASE_GIB + 1.0)
        if not ok:
            return {"overall": "fail", "runtime_id": rt.id, "checks": [{"name": "memory admission (deep)", "status": "fail", "detail": why}]}
    _write_json(job_dir / "request.json", req)
    code, _info = run_process(rt, DOCTOR_SCRIPT, job_dir, "request.json", timeout_s=3600, interrupted=interrupted)
    path = job_dir / "doctor.json"
    if path.is_file() and path.stat().st_size < MAX_RESULT_BYTES:
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = {"overall": "fail", "checks": [{"name": "launch", "status": "fail", "detail": error_from_events(job_dir)}]}
    report["runtime_id"] = rt.id
    report["exit_code"] = code
    report["host"] = {"python": sys.version.split()[0], "platform": sys.platform}
    report["memory_now"] = memory.snapshot()
    return report
