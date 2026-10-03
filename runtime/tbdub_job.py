"""TBDub runtime runner: one job = one dubbed video (or one face-crop preview) with the official TBDub V1.1 Student recipe.

Runs with the runtime's own Python (a separate venv with the pinned upstream checkout and weights), never
inside the ComfyUI process. Usage:

    python tbdub_job.py [--watch-stdin] <job_dir>/job.json

Order of a "generate" job (official inference.py, TaoLiveAIGC/TBDub 19e18e4, Student mode):

1. validate job.json and the inputs in the job directory; check the pinned upstream files (content hashes)
   and the model files (sizes);
2. probe the source video with the configured ffprobe. TBDub works at 25 fps: a 25 fps constant-rate source
   is used as is; anything else is converted to 25 fps with the configured ffmpeg (``fps=25`` filter, lossless
   H.264) when ``fps_policy`` is ``resample_to_25``, or refused (``refuse``). The source's own audio is never used;
3. official ``parse_args`` (manifest validation; Student defaults from the model's config.json: 2 steps,
   sigma shift 1.0, motion from latents, first-clip pre-roll);
4. faces: ``full_frame`` - official MediaPipe preprocessing in its CPU worker process (patch P3), then the
   single-person policy (more than one face in any frame is refused unless ``multiple_faces`` is
   ``highest_score``, the official behaviour); ``cropped`` - official ``load_cropped_inputs`` (an aligned square
   face video, resized to 512x512);
5. length plan with the official helpers (output frames = min(floor(audio * 25), clip-grid length)); a source
   shorter than the output is refused unless ``allow_pingpong`` (the official forward/backward repeat);
6. memory admission for the selected memory mode (exit 5 when refused);
7. build the pipeline (patches P1, P2 for ``stream``), check the weights (gate a for ``stream``);
8. official ``run_inference`` unchanged, with counters, per-clip events and cancellation between clips; the
   finished frames are written by this runner (same libx264 settings as the official writer) and muxed with the
   whole driving audio as AAC, without ``-shortest``;
9. the MP4 is probed and decoded back; result.json records settings, counts, timings and memory.

A "preprocess" job runs steps 1-4 on the CPU only and writes the 512x512 crop preview (no audio) and the
MediaPipe report. Exit codes: 0 ok, 2 invalid job/input, 3 runtime failure, 4 cancelled, 5 memory refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tbdub_patches  # noqa: E402

SCHEMA_VERSION = 1
FPS = 25
CLIP, MOTION = 77, 5
STRIDE = CLIP - MOTION
ACTIONS = ("generate", "preprocess")
FACE_MODES = ("full_frame", "cropped")
FPS_POLICIES = ("resample_to_25", "refuse")
MULTI_FACE = ("refuse", "highest_score")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
DRIVING = "driving.wav"
OUTPUT = "output.mp4"
PREVIEW = "crop_preview.mp4"
MODEL_FILES = [
    ("config.json", 1855),
    ("null_prompt_emb.pt", 4195524),
    ("tbdub_student.safetensors", 12591523048),
    ("Wan2.2_VAE.safetensors", 1409401152),
    ("hubert-large-ll60k/config.json", 1600),
    ("hubert-large-ll60k/preprocessor_config.json", 212),
    ("hubert-large-ll60k/pytorch_model.bin", 1261920069),
    ("face_landmarker.task", 3758596),
]
PREPROCESS_MODEL_FILES = {"config.json", "face_landmarker.task"}
ENV_KEYS = {"CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF"}
SECRET_RE = re.compile(r"(TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY|CREDENTIAL|WANDB_API)", re.I)
JOB_KEYS = {
    "schema_version",
    "job_id",
    "action",
    "upstream_dir",
    "models_dir",
    "ffmpeg",
    "ffprobe",
    "env",
    "source",
    "face_mode",
    "memory_mode",
    "decode_mode",
    "seed",
    "start_frame",
    "fps_policy",
    "allow_pingpong",
    "multiple_faces",
    "video_crf",
    "limits",
    "memory_guard",
    "capture_latents",
}
LIMIT_KEYS = {"max_seconds", "max_source_pixels", "max_source_frames", "max_source_bytes"}
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,80}")
EXIT_OK, EXIT_INVALID, EXIT_FAILED, EXIT_CANCELLED, EXIT_MEMORY = 0, 2, 3, 4, 5


class JobError(Exception):
    """The job file or its inputs are invalid (exit code 2)."""


class Cancelled(Exception):
    """A stop was requested (exit code 4)."""


class MemoryRefused(Exception):
    """The memory admission rule refused to start the GPU part (exit code 5)."""


# --------------------------------------------------------------------------- job validation


def _abs_path(value, what: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 1024 or any(c in value for c in "\0\n\r"):
        raise JobError(f"{what} must be a non-empty path")
    p = Path(value)
    if not p.is_absolute() or ".." in p.parts:
        raise JobError(f"{what} must be an absolute path without '..'")
    return value


def _is_link(p: Path) -> bool:
    is_junction = getattr(p, "is_junction", None)
    return p.is_symlink() or bool(is_junction and is_junction())


def _int(job, key, lo, hi):
    v = job[key]
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise JobError(f"{key} must be an integer in [{lo}, {hi}]")
    return v


def load_job(path: Path) -> dict:
    """Parse and validate job.json (the runtime does not trust the caller's validation)."""
    path = Path(path)
    if path.name != "job.json" or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise JobError("expected a small job.json")
    job = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise JobError("job.json must be an object")
    extra, missing = set(job) - JOB_KEYS, JOB_KEYS - set(job)
    if extra or missing:
        raise JobError(f"job keys: unknown {sorted(extra)}, missing {sorted(missing)}")
    if job["schema_version"] != SCHEMA_VERSION:
        raise JobError(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(job["job_id"], str) or not _JOB_ID_RE.fullmatch(job["job_id"]) or path.parent.name != job["job_id"]:
        raise JobError("job.json must be inside its own job directory named after job_id")
    if job["action"] not in ACTIONS:
        raise JobError(f"action must be one of {ACTIONS}")
    for k in ("upstream_dir", "models_dir", "ffmpeg", "ffprobe"):
        _abs_path(job[k], k)
    env = job["env"]
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise JobError("env must map strings to strings")
    bad = [k for k in env if k not in ENV_KEYS or SECRET_RE.search(k)]
    if bad:
        raise JobError(f"env keys not allowed: {bad}")
    src = job["source"]
    if not isinstance(src, str) or "/" in src or "\\" in src or not src.startswith("source") or Path(src).suffix.lower() not in VIDEO_EXTS:
        raise JobError(f"source must be a file name 'source<ext>' with ext in {VIDEO_EXTS}")
    if job["face_mode"] not in FACE_MODES:
        raise JobError(f"face_mode must be one of {FACE_MODES}")
    if job["memory_mode"] not in tbdub_patches.MEMORY_MODES:
        raise JobError(f"memory_mode must be one of {tbdub_patches.MEMORY_MODES}")
    if job["decode_mode"] not in tbdub_patches.DECODE_MODES:
        raise JobError(f"decode_mode must be one of {tbdub_patches.DECODE_MODES}")
    _int(job, "seed", 0, 2**31 - 1)
    _int(job, "start_frame", 0, 100000)
    _int(job, "video_crf", 0, 40)
    if job["fps_policy"] not in FPS_POLICIES:
        raise JobError(f"fps_policy must be one of {FPS_POLICIES}")
    if job["multiple_faces"] not in MULTI_FACE:
        raise JobError(f"multiple_faces must be one of {MULTI_FACE}")
    for k in ("allow_pingpong", "capture_latents"):
        if not isinstance(job[k], bool):
            raise JobError(f"{k} must be true or false")
    lim = job["limits"]
    if not isinstance(lim, dict) or set(lim) != LIMIT_KEYS or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in lim.values()):
        raise JobError(f"limits must have positive integers {sorted(LIMIT_KEYS)}")
    guard = job["memory_guard"]
    if not isinstance(guard, dict):
        raise JobError("memory_guard must be an object")
    job_dir = path.parent
    if _is_link(job_dir) or any(_is_link(job_dir / n) for n in ("job.json", src, DRIVING)):
        raise JobError("the job directory and its files must not be symbolic links or junctions")
    f = job_dir / src
    if not f.is_file() or f.stat().st_size == 0:
        raise JobError(f"{src} missing from the job directory")
    if f.stat().st_size > lim["max_source_bytes"]:
        raise JobError(f"the source video is {f.stat().st_size} bytes; this runtime accepts up to {lim['max_source_bytes']}")
    if job["action"] == "generate":
        d = job_dir / DRIVING
        if not d.is_file() or d.stat().st_size > 2 * 1024**3:
            raise JobError(f"{DRIVING} missing or too large")
    return job


# --------------------------------------------------------------------------- small helpers


class Events:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")  # noqa: SIM115

    def emit(self, event: str, **kw) -> None:
        self.f.write(json.dumps({"event": event, "t": round(time.time(), 3), **kw}, ensure_ascii=False) + "\n")
        self.f.flush()


class Control:
    """Cooperative stop: a CANCEL file in the job directory, or stdin EOF when --watch-stdin is used (POSIX)."""

    def __init__(self, job_dir: Path, watch_stdin: bool):
        self.cancel_file = job_dir / "CANCEL"
        self.stdin_closed = threading.Event()
        if watch_stdin and os.name != "nt":  # Windows: the caller's job object ends this tree when ComfyUI goes away
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        try:
            fd = sys.stdin.fileno()
            while os.read(fd, 4096):
                pass
        except (OSError, ValueError):
            pass
        self.stdin_closed.set()

    def check(self) -> None:
        if self.stdin_closed.is_set():
            raise Cancelled("the parent process went away")
        if self.cancel_file.exists():
            raise Cancelled("cancel requested")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def upstream_manifest() -> dict:
    return json.loads((HERE / "upstream_manifest.json").read_text(encoding="utf-8"))


def check_upstream(upstream_dir: Path) -> dict:
    man = upstream_manifest()
    bad = {}
    for rel, digest in man["files"].items():
        p = upstream_dir / rel
        if not p.is_file():
            bad[rel] = "missing"
        elif hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            bad[rel] = "modified"
    if bad:
        raise JobError(f"upstream checkout does not match TBDub {man['commit'][:7]}: {dict(list(bad.items())[:5])}")
    return {"repository": man["repository"], "commit": man["commit"], "files_checked": len(man["files"])}


def check_model_files(models_dir: Path, action: str) -> list[dict]:
    problems, out = [], []
    for rel, size in MODEL_FILES:
        if action == "preprocess" and rel not in PREPROCESS_MODEL_FILES:
            continue
        p = models_dir / rel
        if not p.is_file():
            problems.append(f"{rel} missing")
        elif p.stat().st_size != size:
            problems.append(f"{rel} has {p.stat().st_size} bytes, expected {size}")
        else:
            out.append({"file": rel, "bytes": size})
    if problems:
        raise JobError("model files: " + "; ".join(problems))
    return out


def apply_env(env: dict, job_dir: Path) -> None:
    for k in list(os.environ):
        if SECRET_RE.search(k):
            del os.environ[k]  # never let credentials reach the model code
    os.environ.update(env)
    tmp = job_dir / "tmp"
    home = tmp / "home"
    home.mkdir(parents=True, exist_ok=True)
    for k, sub in (
        ("HF_HOME", "hf"),
        ("TORCH_HOME", "torch"),
        ("XDG_CACHE_HOME", "xdg"),
        ("MODELSCOPE_CACHE", "modelscope"),
        ("TBDUB_CACHE_DIR", "hubert-cache"),
    ):
        os.environ[k] = str(tmp / sub)  # nothing is downloaded; stray cache writes stay inside the job
    os.environ["USERPROFILE"] = os.environ["HOME"] = str(home)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled", DIFFSYNTH_SKIP_DOWNLOAD="true")


def configure_ffmpeg(job: dict) -> None:
    """Upstream calls ``ffmpeg`` by name (audio decoding, official writer) and imageio uses IMAGEIO_FFMPEG_EXE:
    both are pointed at the configured executable; its folder goes first on PATH."""
    ff = Path(job["ffmpeg"])
    if not ff.is_file() or ff.stem.lower() != "ffmpeg":
        raise JobError("ffmpeg must point to an existing ffmpeg executable")
    if not Path(job["ffprobe"]).is_file():
        raise JobError("ffprobe must point to an existing ffprobe executable")
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(ff)
    os.environ["PATH"] = os.pathsep.join([str(ff.parent), os.environ.get("PATH", "")])


def _run(argv: list[str], timeout: float, what: str) -> subprocess.CompletedProcess:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    r = subprocess.run(argv, capture_output=True, timeout=timeout, creationflags=flags)  # noqa: S603 - argv list, no shell
    if r.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {r.returncode}): {r.stderr.decode('utf-8', 'replace')[-1200:]}")
    return r


def probe(ffprobe: str, path: Path, count_frames: bool = False) -> dict:
    argv = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,"
        "nb_read_frames,duration,sample_rate,channels,pix_fmt,start_time:stream_side_data=rotation:stream_tags=rotate:format=duration,size,format_name",
        "-of",
        "json",
    ]
    if count_frames:
        argv.append("-count_frames")
    argv.append(str(path))
    return json.loads(_run(argv, 600, "ffprobe").stdout.decode("utf-8"))


def _ratio(s) -> float:
    try:
        a, _, b = str(s).partition("/")
        return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def inspect_source(job: dict, job_dir: Path) -> dict:
    """Probe the source video, apply the size limits and return what was found."""
    src = job_dir / job["source"]
    info = probe(job["ffprobe"], src, count_frames=True)
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not vs:
        raise JobError("the source has no video stream")
    v = vs[0]
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if (v.get("tags") or {}).get("rotate"):
        rot = int(v["tags"]["rotate"])
    frames = int(v.get("nb_read_frames") or v.get("nb_frames") or 0)
    r_fps, avg_fps = _ratio(v.get("r_frame_rate")), _ratio(v.get("avg_frame_rate"))
    lim = job["limits"]
    if w <= 0 or h <= 0 or frames <= 0:
        raise JobError("could not read the source video size or frame count")
    if w * h > lim["max_source_pixels"]:
        raise JobError(f"the source video is {w}x{h}; this runtime accepts up to {lim['max_source_pixels']} pixels per frame (it is not resized silently)")
    seconds = frames / avg_fps if avg_fps > 0 else 0.0
    if frames > lim["max_source_frames"] * (avg_fps / FPS if avg_fps > FPS else 1):
        raise JobError(f"the source video has {frames} frames; this runtime accepts up to {lim['max_source_frames']} (25 fps frames)")
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    return {
        "file": src.name,
        "bytes": src.stat().st_size,
        "container": (info.get("format") or {}).get("format_name"),
        "codec": v.get("codec_name"),
        "width": w,
        "height": h,
        "rotation": rot,
        "frames": frames,
        "r_frame_rate": v.get("r_frame_rate"),
        "avg_frame_rate": v.get("avg_frame_rate"),
        "seconds": round(seconds, 4),
        "constant_25fps": abs(r_fps - FPS) < 1e-6 and abs(avg_fps - FPS) < 1e-6,
        "audio_streams_ignored": len(audio),
    }


def normalise_fps(job: dict, job_dir: Path, src_info: dict, ev: Events) -> tuple[Path, dict]:
    """Use a 25 fps constant-rate source as is; otherwise convert explicitly (or refuse)."""
    src = job_dir / job["source"]
    if src_info["constant_25fps"]:
        return src, {"converted": False}
    if job["fps_policy"] == "refuse":
        raise JobError(
            f"the source runs at {src_info['avg_frame_rate']} fps (r_frame_rate {src_info['r_frame_rate']}); TBDub needs 25 fps. "
            "Set fps_policy to resample_to_25 or convert the video first"
        )
    out = job_dir / "source_25fps.mp4"
    ev.emit("resample", from_fps=src_info["avg_frame_rate"])
    t = time.perf_counter()
    _run(
        [
            job["ffmpeg"],
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "fps=25",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-preset",
            "veryfast",
            str(out),
        ],
        3600,
        "ffmpeg fps conversion",
    )
    after = inspect_source({**job, "source": out.name}, job_dir)
    if not after["constant_25fps"]:
        raise RuntimeError(f"fps conversion did not produce 25 fps: {after}")
    return out, {
        "converted": True,
        "filter": "fps=25",
        "codec": "libx264 -qp 0 (lossless)",
        "frames_after": after["frames"],
        "seconds": round(time.perf_counter() - t, 2),
    }


def parse_official_args(inference, job: dict, video: Path, audio: Path | None, out_dir: Path):
    argv = [
        "--video",
        str(video),
        "--checkpoint-dir",
        job["models_dir"],
        "--inference-mode",
        "student",
        "--output-dir",
        str(out_dir),
        "--seed",
        str(job["seed"]),
        "--start-frame",
        str(job["start_frame"]),
    ]
    argv += ["--audio", str(audio)] if audio else ["--preprocess-only"]
    if job["face_mode"] == "cropped":
        argv.append("--cropped-input")
    try:
        args = inference.parse_args(argv)
    except SystemExit as exc:
        raise JobError(f"the official argument/manifest check failed (exit {exc.code})") from exc
    if job["action"] == "generate":
        expect = {
            "inference_mode": "student",
            "num_student_steps": 2,
            "sigma_shift": 1.0,
            "motion_from_latents": True,
            "student_first_clip_padding": True,
            "cpu_offload": False,
            "per_chunk_audio": False,
            "save_comparison": False,
        }
        got = {k: getattr(args, k) for k in expect}
        if got != expect:
            raise JobError(f"unexpected Student settings from the manifest: {got}")
        if [Path(p).name for p in args.dit_checkpoint] != ["tbdub_student.safetensors"]:
            raise JobError(f"unexpected DiT checkpoint list {args.dit_checkpoint}")
    return args, argv


def faces(inference, preprocessing_mediapipe, job, args, video: Path, audio: Path | None, job_dir: Path, ev: Events) -> tuple:
    """Official face preprocessing (full frame) or cropped loading; returns (sample, face report)."""
    t = time.perf_counter()
    audio_path = str(audio) if audio else str(video)
    if job["face_mode"] == "cropped":
        sample = inference.load_cropped_inputs(str(video), audio_path)
        return sample, {"mode": "cropped", "seconds": round(time.perf_counter() - t, 2)}
    tbdub_patches.install_mediapipe_worker(preprocessing_mediapipe)
    report_path = job_dir / "mediapipe_report.json"
    args.preprocess_report = str(report_path)
    ev.emit("preprocess", step="mediapipe")
    try:
        sample = inference.preprocess_inputs(str(video), audio_path, args)
    except subprocess.CalledProcessError as exc:
        detail = ""
        if report_path.is_file():
            detail = json.loads(report_path.read_text(encoding="utf-8")).get("error", "")
        raise JobError(f"face preprocessing failed: {detail or exc}") from exc
    except RuntimeError as exc:  # official success=false (no face, long gap, frame count change)
        raise JobError(f"face preprocessing failed: {exc}") from exc
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    if not rep.get("success"):
        raise JobError(f"face preprocessing reported failure: {rep.get('error')}")
    diag = rep.get("frame_diagnostics", [])
    multi = [d["frame"] for d in diag if d.get("detected_faces", 0) > 1]
    summary = {
        "mode": "full_frame",
        "backend": rep.get("backend"),
        "mediapipe": rep.get("version"),
        "delegate": rep.get("delegate"),
        "frames": rep.get("frames"),
        "detected_frames": rep.get("detected_frames"),
        "landmark_frames": rep.get("landmark_frames"),
        "interpolated_frames": len(rep.get("interpolated_frames", [])),
        "crop_mode": rep.get("crop_mode"),
        "frames_with_multiple_faces": len(multi),
        "first_multiple_face_frames": multi[:10],
        "multiple_faces_policy": job["multiple_faces"],
        "first_bbox": (rep.get("bboxes") or [None])[0],
        "seconds": round(time.perf_counter() - t, 2),
    }
    if multi and job["multiple_faces"] == "refuse":
        raise JobError(
            f"more than one face was detected in {len(multi)} frame(s) (first: {multi[:5]}); TBDub dubs one person. "
            "Crop the video to one person, or set multiple_faces to highest_score (the official behaviour: the most confident face per frame)"
        )
    return sample, summary


def length_plan(video_utils, sample, job, audio: Path) -> dict:
    total = video_utils.get_total_length(str(audio), clip_num_frames=CLIP, motion_num_frames=MOTION)
    audio_len = video_utils.get_audio_length(str(audio))
    real = min(audio_len, total)
    if real <= 0:
        raise JobError("the driving audio is shorter than one video frame")
    clips = max(1, (real + STRIDE - 1) // STRIDE)
    required = clips * STRIDE
    src_len = len(sample.reference_video) - job["start_frame"]
    if src_len <= 0:
        raise JobError(f"start_frame {job['start_frame']} is beyond the {len(sample.reference_video)} source frames")
    plan = {
        "output_frames": real,
        "audio_frames_floor": audio_len,
        "clip_grid_length": total,
        "clips": clips,
        "frames_per_clip": CLIP,
        "motion_frames": MOTION,
        "stride": STRIDE,
        "reference_frames_needed": required,
        "source_frames_after_start": src_len,
        "start_frame": job["start_frame"],
        "pingpong_frames_in_output": max(0, real - src_len),
        "pingpong_frames_reference_only": max(0, required - max(src_len, real)),
        "note": "output frames = min(floor(audio_seconds*25), clip grid) as in the official script; start_frame skips source frames only, the driving audio always starts at 0",
    }
    if plan["pingpong_frames_in_output"] and not job["allow_pingpong"]:
        raise JobError(
            f"the source has {src_len} frames after start_frame but the speech needs {real}; the official script would repeat the source "
            "forward/backward (ping-pong). Use a longer source or a shorter speech, or set allow_pingpong"
        )
    return plan


def memory_admission(job: dict, src_info: dict, plan_frames: int, ev: Events) -> dict:
    sys.path.insert(0, str(HERE.parent))
    from tbdub_comfy import memory

    cfg = memory.settings(job["memory_guard"])
    pred = memory.predict_job_gib(
        job["memory_mode"], job["decode_mode"], plan_frames, src_info["width"], src_info["height"], src_info["frames"], job["face_mode"] == "full_frame"
    )
    snap = memory.snapshot()
    try:
        import psutil

        mi = psutil.Process().memory_info()
        own = int(getattr(mi, "private", mi.rss)) / memory.GIB
    except Exception:  # noqa: BLE001 - unknown: count nothing as already committed (more conservative)
        own = 0.0
    # The prediction covers this whole process; what it already holds is part of the commit measured now.
    additional = max(0.0, pred["peak_gib"] - own)
    ok, why = memory.check_start(snap, cfg, additional)
    rec = {
        "prediction": pred,
        "process_private_now_gib": round(own, 2),
        "additional_gib": round(additional, 2),
        "snapshot": snap,
        "decision": why,
        "admitted": ok,
    }
    ev.emit("memory_admission", admitted=ok, decision=why)
    if not ok:
        raise MemoryRefused(why)
    return rec


# --------------------------------------------------------------------------- output writing


class Writer:
    """Replaces the official save_video_with_audio for the final video only: same libx264 settings (crf, preset, yuv420p,
    bt709 tags, edge padding to even size), but the whole driving audio is muxed (AAC) without -shortest."""

    def __init__(self, job: dict, job_dir: Path, sample_name: str, audio: Path, ctl: Control, ev: Events):
        self.job, self.job_dir, self.name, self.audio, self.ctl, self.ev = job, job_dir, sample_name, audio, ctl, ev
        self.result: dict | None = None

    def __call__(self, output_video, sample_name, output_dir, audio_path=None, audio_start_idx=None):
        import numpy as np

        if sample_name != f"{self.name}_tbdub" or audio_start_idx is not None:
            raise RuntimeError(f"unexpected save request {sample_name!r}")
        if Path(audio_path).resolve() != self.audio.resolve():
            raise RuntimeError("the official script asked to mux a different audio file")
        self.ctl.check()
        t = time.perf_counter()
        frames = [np.asarray(f.convert("RGB")) for f in output_video]
        h, w = frames[0].shape[:2]
        th, tw = h + h % 2, w + w % 2
        if (th, tw) != (h, w):
            frames = [np.pad(f, ((0, th - h), (0, tw - w), (0, 0)), mode="edge") for f in frames]
        hashes = [hashlib.sha256(np.ascontiguousarray(f).tobytes()).hexdigest() for f in frames]
        out = self.job_dir / OUTPUT
        argv = [
            self.job["ffmpeg"],
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{tw}x{th}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(self.audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-crf",
            str(self.job["video_crf"]),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-y",
            str(out),
        ]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        with open(self.job_dir / "ffmpeg.log", "wb") as log:
            enc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, creationflags=flags)  # noqa: S603
            try:
                for f in frames:
                    enc.stdin.write(np.ascontiguousarray(f).tobytes())
                enc.stdin.close()
                code = enc.wait(timeout=1800)
            except BaseException:
                enc.kill()
                enc.wait(timeout=30)
                out.unlink(missing_ok=True)
                raise
        if code != 0:
            tail = (self.job_dir / "ffmpeg.log").read_bytes()[-1500:].decode("utf-8", "replace")
            raise RuntimeError(f"ffmpeg failed (exit {code}): {tail}")
        (self.job_dir / "frames_sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
        self.result = {
            "frames": len(frames),
            "width": tw,
            "height": th,
            "padded_to_even": (th, tw) != (h, w),
            "frames_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
            "encode_s": round(time.perf_counter() - t, 3),
        }


def write_preview(job: dict, job_dir: Path, frames) -> dict:
    """Crop preview for the Preprocess node: the 512x512 crops at 25 fps, no audio (nothing is cut to an audio length)."""
    import numpy as np

    out = job_dir / PREVIEW
    argv = [
        job["ffmpeg"],
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "512x512",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(out),
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with open(job_dir / "ffmpeg.log", "wb") as log:
        enc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log, creationflags=flags)  # noqa: S603
        for f in frames:
            enc.stdin.write(np.ascontiguousarray(np.asarray(f.convert("RGB"))).tobytes())
        enc.stdin.close()
        code = enc.wait(timeout=1800)
    if code != 0:
        raise RuntimeError(f"ffmpeg preview failed (exit {code})")
    return {"file": out.name, "frames": len(frames), "sha256": _sha256_file(out)}


def verify_output(job: dict, path: Path, frames: int, width: int, height: int, audio_seconds: float) -> dict:
    """Probe and decode the MP4 completely: exactly one H.264 video and one AAC audio stream, the expected frame count and
    size, 25 fps, and audio as long as the driving speech (AAC adds at most two 1024-sample frames of padding)."""
    info = probe(job["ffprobe"], path, count_frames=True)
    streams = info.get("streams", [])
    vs = [s for s in streams if s.get("codec_type") == "video"]
    as_ = [s for s in streams if s.get("codec_type") == "audio"]
    if len(vs) != 1 or len(as_) != 1 or len(streams) != 2:
        raise RuntimeError(f"output must have one video and one audio stream, got {[s.get('codec_type') for s in streams]}")
    v, a = vs[0], as_[0]
    n = int(v.get("nb_read_frames") or 0)
    if n != frames or (int(v["width"]), int(v["height"])) != (width, height) or abs(_ratio(v.get("avg_frame_rate")) - FPS) > 1e-6:
        raise RuntimeError(
            f"unexpected output video: {n} frames {v.get('width')}x{v.get('height')} @ {v.get('avg_frame_rate')} (expected {frames} {width}x{height} @ 25)"
        )
    r = _run(
        [job["ffmpeg"], "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le", "-ac", "1", "-ar", "48000", "-"],
        600,
        "audio decode",
    )
    dec_s = len(r.stdout) / 2 / 48000
    sr = int(a.get("sample_rate") or 0)
    tol = 2 * 1024 / max(sr, 1) + 0.01
    if not audio_seconds - 0.01 <= dec_s <= audio_seconds + tol:
        raise RuntimeError(f"muxed audio lasts {dec_s:.3f} s, driving audio {audio_seconds:.3f} s")
    return {
        "video": {
            "codec": v.get("codec_name"),
            "frames": n,
            "width": width,
            "height": height,
            "fps": FPS,
            "seconds": round(n / FPS, 4),
            "pix_fmt": v.get("pix_fmt"),
        },
        "audio": {
            "codec": a.get("codec_name"),
            "sample_rate": sr,
            "channels": a.get("channels"),
            "decoded_seconds": round(dec_s, 4),
            "driving_seconds": round(audio_seconds, 4),
            "extends_past_last_frame_s": round(dec_s - n / FPS, 4),
        },
    }


def wav_seconds(path: Path) -> float:
    """Duration of the job's driving.wav (written by the client: PCM or IEEE-float WAV) from its header."""
    import struct

    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise JobError("driving.wav is not a WAV file")
        rate = block = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"fmt ":
                fmt = f.read(size)
                _tag, _ch, rate, _bps, block = struct.unpack("<HHIIH", fmt[:14])
            elif cid == b"data":
                if not rate or not block:
                    raise JobError("driving.wav has no fmt chunk before data")
                return size / block / rate
            else:
                f.seek(size + (size & 1), 1)
    raise JobError("driving.wav has no data chunk")


# --------------------------------------------------------------------------- memory sampling


class MemorySampler:
    """Samples this process's private bytes and the system commit every 0.5 s (peaks for the report)."""

    def __init__(self):
        self.peak_private = 0
        self.peak_commit = 0.0
        self.base_commit = None
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import psutil

            sys.path.insert(0, str(HERE.parent))
            from tbdub_comfy import memory

            proc = psutil.Process()
            while not self._stop.is_set():
                mi = proc.memory_info()
                self.peak_private = max(self.peak_private, int(getattr(mi, "private", mi.rss)))
                s = memory.snapshot()
                if s.get("commit_gib"):
                    if self.base_commit is None:
                        self.base_commit = s["commit_gib"]
                    self.peak_commit = max(self.peak_commit, s["commit_gib"])
                self._stop.wait(0.5)
        except Exception:  # noqa: BLE001 - reporting only
            pass

    def report(self) -> dict:
        self._stop.set()
        return {
            "process_peak_private_gib": round(self.peak_private / 2**30, 3),
            "system_commit_at_start_gib": self.base_commit,
            "system_commit_peak_gib": self.peak_commit,
        }


def cuda_mark(torch, phases: dict, name: str) -> None:
    torch.cuda.synchronize()
    phases[name] = {
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
    }
    torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- the job


def run_generate(job: dict, job_dir: Path, ev: Events, ctl: Control) -> dict:
    t_job = time.perf_counter()
    timings: dict = {}
    up = tbdub_patches.ensure_upstream_on_path(job["upstream_dir"])
    upstream = check_upstream(up)
    models = check_model_files(Path(job["models_dir"]), job["action"])
    configure_ffmpeg(job)
    src_info = inspect_source(job, job_dir)
    audio = job_dir / DRIVING
    audio_seconds = wav_seconds(audio) if job["action"] == "generate" else None
    if audio_seconds is not None and audio_seconds > job["limits"]["max_seconds"]:
        raise JobError(f"the driving audio is {audio_seconds:.1f} s long; this runtime accepts up to {job['limits']['max_seconds']} s (it is not cut)")
    video, fps_info = normalise_fps(job, job_dir, src_info, ev)
    ctl.check()
    t = time.perf_counter()
    import inference  # the official script as a module (its __main__ block does not run)
    import preprocessing_mediapipe
    import video_utils

    for mod in (inference, preprocessing_mediapipe, video_utils):
        if not Path(mod.__file__).resolve().is_relative_to(up) and mod is not preprocessing_mediapipe:
            raise JobError(f"{mod.__name__} was imported from outside the pinned checkout")
    timings["import_s"] = round(time.perf_counter() - t, 3)
    out_dir = job_dir / "official_out"
    out_dir.mkdir(exist_ok=True)
    args, official_argv = parse_official_args(inference, job, video, audio if job["action"] == "generate" else None, out_dir)

    t = time.perf_counter()
    sample, face = faces(inference, preprocessing_mediapipe, job, args, video, audio if job["action"] == "generate" else None, job_dir, ev)
    inference.validate_sample(sample)
    if job["face_mode"] == "cropped":
        if abs(src_info["width"] - src_info["height"]) > 0.02 * max(src_info["width"], src_info["height"]):
            raise JobError(
                f"cropped mode expects an aligned square face video; this one is {src_info['width']}x{src_info['height']} (it would be stretched to 512x512)"
            )
    timings["preprocess_s"] = round(time.perf_counter() - t, 3)
    ctl.check()
    base = {
        "upstream": upstream,
        "models": models,
        "source": src_info,
        "fps": fps_info,
        "faces": face,
        "official_argv": official_argv,
        "patches": {k: v for k, v in tbdub_patches.PATCHES.items() if k == "P3" and job["face_mode"] == "full_frame"},
    }

    if job["action"] == "preprocess":
        frames = sample.reference_video[job["start_frame"] :]
        if not frames:
            raise JobError("start_frame is beyond the source frames")
        prev = write_preview(job, job_dir, frames)
        timings["total_s"] = round(time.perf_counter() - t_job, 3)
        return {"status": "ok", "output": PREVIEW, "sha256": prev["sha256"], "preview": prev, "timings": timings, **base}

    plan = length_plan(video_utils, sample, job, audio)
    ev.emit("plan", clips=plan["clips"], frames=plan["output_frames"])
    admission = memory_admission(job, src_info, plan["output_frames"], ev)
    ctl.check()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this runtime")
    sampler = MemorySampler()
    phases: dict = {}
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    used = {"P1"} | ({"P2"} if job["memory_mode"] == "stream" else set()) | ({"P3"} if job["face_mode"] == "full_frame" else set())
    used |= {"P4"} if job["decode_mode"] == "frame_chunks" else set()
    base["patches"] = {k: v for k, v in tbdub_patches.PATCHES.items() if k in used}
    tbdub_patches.install_reader()
    ev.emit("loading", memory_mode=job["memory_mode"], decode_mode=job["decode_mode"])
    pipeline, prompt_embedding = tbdub_patches.build_pipeline(inference, args, job["memory_mode"])
    if job["decode_mode"] == "frame_chunks":
        base["decoder_convs_chunked"] = tbdub_patches.install_decoder_conv_chunks(pipeline.vae, 1)
    timings["load_s"] = round(time.perf_counter() - t, 3)
    cuda_mark(torch, phases, "load")
    weights = {
        "dit": "tbdub_student.safetensors (BF16, complete Student checkpoint)",
        "vae": "Wan2.2_VAE.safetensors (BF16)",
        "audio_encoder": "hubert-large-ll60k (FP32, layers 9-12)",
        "prompt_embedding": "null_prompt_emb.pt (weights_only=True)",
        "audio_proj_in": tbdub_patches.check_audio_proj_dim(args.dit_checkpoint[0]),
    }
    if job["memory_mode"] == "stream":
        cov = tbdub_patches.dit_weight_coverage(pipeline.dit)
        weights["stream_coverage"] = cov
        if cov["not_disk_backed_count"] or cov["non_meta_count"] or cov["buffers_not_from_checkpoint"]:
            raise RuntimeError(f"stream mode: DiT weights not fully backed by the checkpoint: {cov}")
    ev.emit("loaded", seconds=timings["load_s"])
    ctl.check()

    counts = {"clips": 0, "dit_calls": 0, "vae_encode_calls": 0, "vae_decode_calls": 0, "hubert_feature_calls": 0}
    per_clip: list = []
    model_fn = pipeline.model_fn

    def counted_model_fn(*a, **k):
        counts["dit_calls"] += 1
        return model_fn(*a, **k)

    pipeline.model_fn = counted_model_fn
    vae = pipeline.vae
    enc, dec = vae.encode, vae.decode

    def counted_encode(*a, **k):
        counts["vae_encode_calls"] += 1
        return enc(*a, **k)

    def counted_decode(latents, *a, **k):
        counts["vae_decode_calls"] += 1
        if job["capture_latents"]:
            from safetensors.torch import save_file

            save_file({"latents": latents.detach().contiguous().cpu()}, str(job_dir / "final_latents.safetensors"))
        lat = latents.detach().contiguous().cpu()
        digest = hashlib.sha256(lat.view(torch.int16).numpy().tobytes() if lat.dtype == torch.bfloat16 else lat.numpy().tobytes()).hexdigest()
        final["latents"] = {"shape": list(latents.shape), "dtype": str(latents.dtype).replace("torch.", ""), "sha256": digest}
        cuda_mark(torch, phases, "denoise_clips")
        ctl.check()
        ev.emit("decode", latent_frames=int(latents.shape[2]))
        t1 = time.perf_counter()
        y = dec(latents, *a, **k)
        torch.cuda.synchronize()
        timings["final_decode_s"] = round(time.perf_counter() - t1, 3)
        cuda_mark(torch, phases, "final_decode")
        # Memory only (no effect on values): give the decoder's cached CUDA blocks back before the CPU-side colour
        # correction, paste-back and encoding, so their buffers do not stack on top of the decode's peak.
        torch.cuda.empty_cache()
        phases["final_decode"]["reserved_after_release_gib"] = round(torch.cuda.memory_reserved() / 2**30, 3)
        return y

    vae.encode, vae.decode = counted_encode, counted_decode
    hub = pipeline.hubert_processor
    extract = hub._extract_features

    def counted_extract(*a, **k):
        counts["hubert_feature_calls"] += 1
        return extract(*a, **k)

    hub._extract_features = counted_extract
    final: dict = {}

    def release_hubert(res) -> None:
        """Memory only: the official loop extracts the HuBERT features once (first clip) and passes them to every later
        clip, so the HuBERT model is idle afterwards. Its GPU weights are released; a later call would raise instead of
        silently recomputing."""
        feats = res[1].get("hubert_feat") if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict) else None
        if feats is None or counts["hubert_feature_calls"] != 1:
            return
        hub.model.to("meta")

        def released(*a, **k):
            raise RuntimeError("HuBERT was released after the first clip; the official loop should reuse the cached features")

        hub._extract_features = released
        torch.cuda.empty_cache()
        final["hubert_released_after_clip"] = 1

    class PipelineProxy:
        """What run_inference sees as ``pipeline``: each call is one clip; cancellation is checked between clips."""

        def __call__(self, **kw):
            ctl.check()
            i = counts["clips"]
            torch.cuda.synchronize()
            c0 = time.perf_counter()
            calls0 = counts["dit_calls"]
            res = pipeline(**kw)
            torch.cuda.synchronize()
            counts["clips"] += 1
            if i == 0:
                release_hubert(res)
            per_clip.append(
                {
                    "clip": i + 1,
                    "seconds": round(time.perf_counter() - c0, 3),
                    "dit_calls": counts["dit_calls"] - calls0,
                    "seed": kw.get("seed"),
                    "audio_start": kw.get("start_idx"),
                    "motion_from": "latents" if kw.get("motion_latents") is not None else "pre-roll frames",
                }
            )
            ev.emit("progress", clip=i + 1, clips=plan["clips"])
            return res

        def __getattr__(self, name):
            return getattr(pipeline, name)

    writer = Writer(job, job_dir, "sample", audio, ctl, ev)
    inference.save_video_with_audio = writer
    t = time.perf_counter()
    inference.run_inference(PipelineProxy(), prompt_embedding, sample, "sample", args)
    timings["generate_s"] = round(time.perf_counter() - t, 3)
    if writer.result is None:
        raise RuntimeError("the official run finished without writing the output video")
    expect = {"clips": plan["clips"], "dit_calls": plan["clips"] * 2, "vae_decode_calls": 1, "hubert_feature_calls": 1}
    bad = {k: (counts[k], v) for k, v in expect.items() if counts[k] != v}
    if bad:
        raise RuntimeError(f"unexpected call counts (got, expected): {bad}")
    t = time.perf_counter()
    check = verify_output(job, job_dir / OUTPUT, plan["output_frames"], writer.result["width"], writer.result["height"], audio_seconds)
    timings["verify_s"] = round(time.perf_counter() - t, 3)
    timings["total_s"] = round(time.perf_counter() - t_job, 3)
    mem = sampler.report()
    mem["cuda_phases"] = phases
    from diffsynth.models import tbdub_dit

    attention = (
        "flash_attn_3"
        if getattr(tbdub_dit, "FLASH_ATTN_3_AVAILABLE", False)
        else "flash_attn_2"
        if getattr(tbdub_dit, "FLASH_ATTN_2_AVAILABLE", False)
        else "sageattention"
        if getattr(tbdub_dit, "SAGE_ATTN_AVAILABLE", False)
        else "torch_sdpa"
    )
    return {
        "status": "ok",
        "output": OUTPUT,
        "sha256": _sha256_file(job_dir / OUTPUT),
        **base,
        "memory_mode": job["memory_mode"],
        "decode_mode": job["decode_mode"],
        "settings": {
            "inference_mode": "student",
            "num_student_steps": args.num_student_steps,
            "sigma_shift": args.sigma_shift,
            "motion_from_latents": args.motion_from_latents,
            "student_first_clip_padding": args.student_first_clip_padding,
            "cfg_merge": False,
            "replace_border_latents": True,
            "replace_border_width": 1,
            "seed": args.seed,
            "clip_seeds": [args.seed + i for i in range(plan["clips"])],
            "dtype": "bf16 (DiT, VAE), fp32 (HuBERT)",
            "resolution": [512, 512],
            "fps": FPS,
            "video_crf": job["video_crf"],
            "face_mode": job["face_mode"],
        },
        "plan": plan,
        "counts": counts,
        "per_clip": per_clip,
        "final_latents": final.get("latents"),
        "frames": writer.result,
        "verify": check,
        "audio": {"driving_seconds": round(audio_seconds, 4), "muxed": "whole driving audio, AAC 192 kb/s, no -shortest", "source_audio": "dropped"},
        "attention_backend": attention,
        "weights": weights,
        "memory": {"admission": admission, **mem},
        "timings": timings,
    }


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "diffusers", "safetensors", "mediapipe", "numpy", "opencv-contrib-python", "imageio-ffmpeg"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-stdin", action="store_true", help="treat stdin EOF as 'the parent is gone' and stop")
    ap.add_argument("job")
    a = ap.parse_args(argv)
    job_path = Path(a.job).resolve()
    job_dir = job_path.parent
    events = Events(job_dir / "events.jsonl")
    t0 = time.time()
    events.emit("started", pid=os.getpid())
    try:
        job = load_job(job_path)
    except (JobError, OSError, ValueError) as exc:
        events.emit("invalid_job", error=str(exc)[:1000])
        return EXIT_INVALID
    ctl = Control(job_dir, a.watch_stdin)
    apply_env(job["env"], job_dir)
    if job["action"] == "preprocess":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    try:
        result = run_generate(job, job_dir, events, ctl)
        result.update(job_id=job["job_id"], action=job["action"], versions=versions(), process_seconds=round(time.time() - t0, 3))
        _write_json(job_dir / "result.json", result)
        events.emit("done", seconds=round(time.time() - t0, 3))
        return EXIT_OK
    except Cancelled as exc:
        events.emit("cancelled", reason=str(exc))
        return EXIT_CANCELLED
    except MemoryRefused as exc:
        events.emit("failed", error_type="MemoryRefused", error=str(exc)[:2000])
        return EXIT_MEMORY
    except JobError as exc:
        events.emit("failed", error_type="JobError", error=str(exc)[:2000])
        return EXIT_INVALID
    except BaseException as exc:  # noqa: BLE001
        import traceback

        (job_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        events.emit("failed", error_type=type(exc).__name__, error=str(exc)[:2000])
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
