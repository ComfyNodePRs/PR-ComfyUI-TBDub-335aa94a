"""ComfyUI nodes. Importing this module loads no CUDA, no model and no upstream code."""

from __future__ import annotations

import json
import time

from . import client
from .config import CONFIG_ENV, CONFIG_FILENAME, ConfigError, config_path, load_runtimes

NO_RUNTIME = "(no runtime configured)"
RUNTIME_DEFAULT = "runtime default"
MEMORY_HELP = (
    "stream: the 12.6 GB Student DiT stays in its file and each layer is read right before it runs (patch P2; slower, "
    "about 11 GiB less GPU/system memory). resident: the upstream default, everything on the GPU. 'runtime default' uses "
    "the runtime's configured mode."
)
DECODE_HELP = (
    "official: the upstream VAE decode (needs several GiB more memory during the final decode; one run passed 20.5 GiB process "
    "memory before it was stopped). frame_chunks (opt-in): the decoder's "
    "3D convolutions run one frame at a time (patch P4, about half the decode memory); changes the output, NOT bit-identical "
    "to the original decoder (on random latents at 256-320 px: max about 4 levels of 255, mean about 0.1; 512x512 not measured)."
)
FACE_HELP = (
    "full_frame: find the face with MediaPipe (CPU), dub the 512x512 crop and paste it back into the original frames. "
    "cropped: the video is already an aligned, square face crop (it is resized to 512x512)."
)


def _runtime_ids() -> list[str]:
    try:
        ids = sorted(load_runtimes())
    except ConfigError:
        ids = []
    return ids or [NO_RUNTIME]


def _resolve(runtime_id: str):
    try:
        runtimes = load_runtimes()
    except ConfigError as exc:
        raise ValueError(f"TBDub runtime config is invalid: {exc}") from exc
    if runtime_id not in runtimes:
        where = config_path()
        raise ValueError(
            f"TBDub runtime {runtime_id!r} is not configured. An administrator registers runtimes in "
            f"{where if where else CONFIG_FILENAME} (or the file named by {CONFIG_ENV}); see the README."
        )
    return runtimes[runtime_id]


def _runtime_from(runtime):
    if not isinstance(runtime, dict) or "runtime_id" not in runtime:
        raise ValueError("connect a TBDub Runtime node")
    return _resolve(runtime["runtime_id"])


def _audio_to_array(audio):
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("connect an AUDIO input (for example Load Audio)")
    wav = audio["waveform"]
    if not hasattr(wav, "ndim") or wav.ndim != 3:
        raise ValueError("AUDIO waveform must be batch x channels x samples")
    if wav.shape[0] != 1:
        raise ValueError(f"TBDub takes one audio clip; this AUDIO batch has {wav.shape[0]}")
    return wav[0].detach().cpu().float().numpy(), int(audio["sample_rate"])


def _video_check(video):
    if video is None or not (hasattr(video, "get_stream_source") or hasattr(video, "save_to")):
        raise ValueError("connect a VIDEO (for example Load Video)")
    return video


class TBDubRuntime:
    """Select an administrator-registered runtime (a separate Python environment with TBDub and its weights)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"runtime_id": (_runtime_ids(), {"tooltip": f"Runtimes come from {CONFIG_FILENAME} (administrator config), never from the workflow."})},
            "optional": {
                "memory_mode": ([RUNTIME_DEFAULT, *client.MEMORY_MODES], {"default": RUNTIME_DEFAULT, "tooltip": MEMORY_HELP}),
                "decode_mode": (list(client.DECODE_MODES), {"default": "official", "tooltip": DECODE_HELP}),
            },
        }

    RETURN_TYPES = ("TBDUB_RUNTIME",)
    RETURN_NAMES = ("runtime",)
    FUNCTION = "select"
    CATEGORY = "TBDub"
    DESCRIPTION = "Pick a TBDub runtime registered by the administrator, and its memory and decode modes."

    def select(self, runtime_id, memory_mode=RUNTIME_DEFAULT, decode_mode="official"):
        rt = _resolve(runtime_id)
        if memory_mode not in (RUNTIME_DEFAULT, *client.MEMORY_MODES):
            raise ValueError(f"memory_mode must be one of {client.MEMORY_MODES}")
        if decode_mode not in client.DECODE_MODES:
            raise ValueError(f"decode_mode must be one of {client.DECODE_MODES}")
        return ({"runtime_id": rt.id, "memory_mode": None if memory_mode == RUNTIME_DEFAULT else memory_mode, "decode_mode": decode_mode},)


class TBDubGenerate:
    """Visual dubbing: an existing video + new speech -> the same video with lip motion for the new speech (TBDub V1.1 Student, 2 steps)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "runtime": ("TBDUB_RUNTIME",),
                "video": (
                    "VIDEO",
                    {"tooltip": "One person, face visible. Its own audio is not used. Non-25 fps video is converted to 25 fps (see fps_policy)."},
                ),
                "audio": ("AUDIO", {"tooltip": "The new speech. It becomes the output's audio track, whole and unchanged (AAC)."}),
                "face_mode": (list(client.FACE_MODES), {"default": "full_frame", "tooltip": FACE_HELP}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1, "tooltip": "Official default 42; clip i uses seed + i."}),
            },
            "optional": {
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Skip this many source frames; the speech always starts at 0."}),
                "allow_pingpong": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "If the source is shorter than the speech, repeat it forward/backward (official behaviour). Off: refuse."},
                ),
                "multiple_faces": (
                    list(client.MULTI_FACE),
                    {
                        "default": "refuse",
                        "tooltip": "refuse: stop if any frame shows more than one face. highest_score: official behaviour (most confident face per frame).",
                    },
                ),
                "fps_policy": (
                    list(client.FPS_POLICIES),
                    {
                        "default": "resample_to_25",
                        "tooltip": "TBDub works at 25 fps. resample_to_25: convert other rates with ffmpeg's fps filter (reported). refuse: stop.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "report")
    FUNCTION = "generate"
    CATEGORY = "TBDub"
    DESCRIPTION = "Redub an existing video with new speech (TBDub V1.1 Student). Returns the dubbed VIDEO (with the new speech as audio) and a JSON report."

    def generate(self, runtime, video, audio, face_mode, seed, start_frame=0, allow_pingpong=False, multiple_faces="refuse", fps_policy="resample_to_25"):
        import comfy.model_management as mm
        import comfy.utils
        from comfy_api.latest import InputImpl

        rt = _runtime_from(runtime)
        wav, sr = _audio_to_array(audio)
        pbar = comfy.utils.ProgressBar(1)
        t0 = time.time()
        try:
            outcome = client.generate(
                rt,
                _video_check(video),
                wav,
                sr,
                face_mode=face_mode,
                memory_mode=runtime.get("memory_mode"),
                decode_mode=runtime.get("decode_mode", "official"),
                seed=int(seed),
                start_frame=int(start_frame),
                fps_policy=fps_policy,
                allow_pingpong=bool(allow_pingpong),
                multiple_faces=multiple_faces,
                interrupted=mm.processing_interrupted,
                on_progress=lambda done, total: pbar.update_absolute(done, total),
            )
        except client.JobCancelled as exc:
            raise mm.InterruptProcessingException() from exc
        except client.MemoryRefused as exc:
            raise RuntimeError(str(exc)) from exc
        report = _report(outcome, rt, time.time() - t0)
        return (InputImpl.VideoFromFile(str(outcome.video)), json.dumps(report, indent=1, ensure_ascii=False, default=str))


class TBDubPreprocess:
    """Preview the face crops TBDub will dub (MediaPipe on the CPU; no GPU, no model)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "runtime": ("TBDUB_RUNTIME",),
                "video": ("VIDEO",),
                "face_mode": (list(client.FACE_MODES), {"default": "full_frame", "tooltip": FACE_HELP}),
            },
            "optional": {
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "multiple_faces": (list(client.MULTI_FACE), {"default": "refuse"}),
                "fps_policy": (list(client.FPS_POLICIES), {"default": "resample_to_25"}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("crop_preview", "report")
    FUNCTION = "preprocess"
    CATEGORY = "TBDub"
    DESCRIPTION = "Run TBDub's official MediaPipe face preprocessing only and show the 512x512 crops (no audio). Useful before a long Generate."

    def preprocess(self, runtime, video, face_mode, start_frame=0, multiple_faces="refuse", fps_policy="resample_to_25"):
        import comfy.model_management as mm
        from comfy_api.latest import InputImpl

        rt = _runtime_from(runtime)
        try:
            outcome = client.preprocess(
                rt,
                _video_check(video),
                face_mode=face_mode,
                start_frame=int(start_frame),
                fps_policy=fps_policy,
                multiple_faces=multiple_faces,
                interrupted=mm.processing_interrupted,
            )
        except client.JobCancelled as exc:
            raise mm.InterruptProcessingException() from exc
        r = outcome.result
        rep = {
            "runtime_id": rt.id,
            "job": outcome.job_dir.name,
            **{k: r.get(k) for k in ("faces", "source", "fps", "preview", "patches", "timings", "upstream")},
        }
        return (InputImpl.VideoFromFile(str(outcome.video)), json.dumps(rep, indent=1, ensure_ascii=False, default=str))


def _report(outcome: client.JobOutcome, rt, wall_s: float) -> dict:
    r = outcome.result
    keep = (
        "memory_mode",
        "decode_mode",
        "patches",
        "settings",
        "plan",
        "counts",
        "per_clip",
        "faces",
        "source",
        "fps",
        "frames",
        "verify",
        "audio",
        "attention_backend",
        "weights",
        "memory",
        "timings",
        "final_latents",
        "upstream",
        "versions",
        "sha256",
        "process_seconds",
    )
    rep = {"runtime_id": rt.id, "job": outcome.job_dir.name, "wall_seconds": round(wall_s, 2)}
    rep.update({k: r[k] for k in keep if k in r})
    secs = (r.get("audio") or {}).get("driving_seconds")
    if secs:
        rep["wall_seconds_per_audio_second"] = round(wall_s / secs, 2)
    rep["host"] = r.get("host")
    return rep


class TBDubDoctor:
    """Check a runtime: pinned upstream files, model files, ffmpeg, CUDA, attention backend (deep: hashes, weights, GPU kernels)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "runtime_id": (_runtime_ids(),),
                "deep": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Hash every model file (~15 GB of reads), check the weights against the model classes and run a small GPU kernel.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "check"
    CATEGORY = "TBDub"
    OUTPUT_NODE = True
    DESCRIPTION = "Diagnose a TBDub runtime without generating a video."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return time.time()

    def check(self, runtime_id, deep):
        import comfy.model_management as mm

        where = config_path()
        try:
            runtimes = load_runtimes()
        except ConfigError as exc:
            report = {"overall": "fail", "config": str(where), "error": str(exc)}
            return {"ui": {"text": [f"config error: {exc}"]}, "result": (json.dumps(report, indent=1),)}
        if runtime_id not in runtimes:
            report = {
                "overall": "fail",
                "config": str(where),
                "error": f"no runtime {runtime_id!r}; create {CONFIG_FILENAME} (see examples/ and the README)",
                "configured": sorted(runtimes),
            }
            return {"ui": {"text": [report["error"]]}, "result": (json.dumps(report, indent=1),)}
        try:
            report = client.doctor(runtimes[runtime_id], deep=bool(deep), interrupted=mm.processing_interrupted)
        except client.JobCancelled as exc:
            raise mm.InterruptProcessingException() from exc
        lines = [f"{runtime_id}: {report.get('overall')}"] + [f"{c['status']:>4}  {c['name']}" for c in report.get("checks", [])]
        return {"ui": {"text": ["\n".join(lines)]}, "result": (json.dumps(report, indent=1, ensure_ascii=False, default=str),)}


NODE_CLASS_MAPPINGS = {
    "TBDubRuntime": TBDubRuntime,
    "TBDubPreprocess": TBDubPreprocess,
    "TBDubGenerate": TBDubGenerate,
    "TBDubDoctor": TBDubDoctor,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TBDubRuntime": "TBDub Runtime",
    "TBDubPreprocess": "TBDub Preprocess (face crop preview)",
    "TBDubGenerate": "TBDub Generate (video + new speech)",
    "TBDubDoctor": "TBDub Doctor",
}
