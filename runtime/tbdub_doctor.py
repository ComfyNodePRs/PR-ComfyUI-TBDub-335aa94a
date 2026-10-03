"""TBDub runtime doctor: check a runtime without generating a video.

    python tbdub_doctor.py [--watch-stdin] <job_dir>/request.json

Light (default): Python and package versions, a single OpenCV package, CPU-only JAX, the pinned upstream files
(content hashes), the TBDub manifest (official validation), model file sizes, ffmpeg/ffprobe versions, CUDA
visibility (no CUDA context is created), the attention backend upstream will use.
Deep (``"deep": true``): additionally SHA-256 of every model file against the pinned values, the safetensors
headers against the model classes built on the meta device (keys, shapes, dtypes; audio projection input 4096),
``weights_only`` loads of the prompt embedding, the MediaPipe landmarker loaded the way the runtime loads it (P3),
and one real BF16 matmul + SDPA call on the GPU (creates a CUDA context; small tensors only).
Writes doctor.json in the job directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tbdub_patches  # noqa: E402
from tbdub_job import MODEL_FILES, SECRET_RE, _abs_path, apply_env, check_upstream  # noqa: E402

MODEL_SHA256 = {
    "config.json": "6d4cab684c9173ac024d0e5a26c05d555fc819521ddb43beae83e8c6efdf499e",
    "null_prompt_emb.pt": "57d6955bbb65afb6f013189edc7db55dd4f55a9964d8d5fc2c77524147386cb1",
    "tbdub_student.safetensors": "4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6",
    "Wan2.2_VAE.safetensors": "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996",
    "hubert-large-ll60k/config.json": "52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16",
    "hubert-large-ll60k/preprocessor_config.json": "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335",
    "hubert-large-ll60k/pytorch_model.bin": "45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}
REQ_KEYS = {"schema_version", "job_id", "upstream_dir", "models_dir", "ffmpeg", "ffprobe", "env", "deep"}
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,80}")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, detail="", warn=False):
        self.checks.append({"name": name, "status": "pass" if ok else ("warn" if warn else "fail"), "detail": detail})

    def run(self, name, fn, warn=False):
        t = time.perf_counter()
        try:
            detail = fn()
            self.add(name, True, detail if detail is not None else "")
        except Exception as exc:  # noqa: BLE001 - every check reports, none aborts the doctor
            self.add(name, False, f"{type(exc).__name__}: {str(exc)[:800]}", warn=warn)
        self.checks[-1]["seconds"] = round(time.perf_counter() - t, 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-stdin", action="store_true")
    ap.add_argument("request")
    a = ap.parse_args(argv)
    path = Path(a.request).resolve()
    job_dir = path.parent
    req = json.loads(path.read_text(encoding="utf-8"))
    if set(req) != REQ_KEYS or req.get("schema_version") != 1 or not _JOB_ID_RE.fullmatch(str(req.get("job_id"))) or job_dir.name != req["job_id"]:
        (job_dir / "doctor.json").write_text(
            json.dumps({"overall": "fail", "checks": [{"name": "request", "status": "fail", "detail": "invalid request.json"}]}), encoding="utf-8"
        )
        return 2
    for k in ("upstream_dir", "models_dir", "ffmpeg", "ffprobe"):
        _abs_path(req[k], k)
    env = {k: v for k, v in req["env"].items() if not SECRET_RE.search(k)}
    apply_env(env, job_dir)
    deep = bool(req["deep"])
    up = Path(req["upstream_dir"])
    models = Path(req["models_dir"])
    rep = Report()

    def versions():
        import importlib.metadata as md

        names = (
            "torch",
            "torchvision",
            "transformers",
            "diffusers",
            "safetensors",
            "mediapipe",
            "protobuf",
            "jax",
            "jaxlib",
            "numpy",
            "scipy",
            "scikit-image",
            "imageio",
            "imageio-ffmpeg",
            "einops",
            "psutil",
        )
        out = {"python": sys.version.split()[0]}
        for n in names:
            try:
                out[n] = md.version(n)
            except md.PackageNotFoundError:
                out[n] = None
        opencv = sorted(d.metadata["Name"] for d in md.distributions() if d.metadata["Name"] and d.metadata["Name"].lower().startswith("opencv"))
        out["opencv_packages"] = opencv
        if len(opencv) != 1:
            raise RuntimeError(f"exactly one OpenCV package expected, found {opencv}")
        if out["mediapipe"] != "0.10.21":
            raise RuntimeError(f"mediapipe {out['mediapipe']} installed; the TBDub manifest requires 0.10.21")
        return out

    rep.run("python packages", versions)
    rep.run("upstream checkout (pinned file hashes)", lambda: check_upstream(up))

    def manifest():
        tbdub_patches.ensure_upstream_on_path(up)
        import runtime_config

        data = json.loads((models / "config.json").read_text(encoding="utf-8"))
        runtime_config.validate_manifest(data, "student")
        v = data["variants"]["student"]
        return {
            "student_steps": v["num_inference_steps"],
            "sigma_shift": v["sigma_shift"],
            "motion_from_latents": v["motion_from_latents"],
            "checkpoint": v["checkpoints"],
            "cpu_offload_default": data["generation"]["cpu_offload"],
        }

    rep.run("TBDub manifest (official validation, Student)", manifest)

    def sizes():
        bad = []
        for rel, size in MODEL_FILES:
            p = models / rel
            if not p.is_file():
                bad.append(f"{rel} missing")
            elif p.stat().st_size != size:
                bad.append(f"{rel}: {p.stat().st_size} bytes, expected {size}")
        if bad:
            raise RuntimeError("; ".join(bad))
        teacher = models / "tbdub_teacher.safetensors"
        return {"files": len(MODEL_FILES), "teacher_present": teacher.exists()}

    rep.run("model files (sizes)", sizes)

    def tool(exe):
        def run():
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            r = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, timeout=60, creationflags=flags)  # noqa: S603
            if r.returncode != 0:
                raise RuntimeError(f"exit {r.returncode}")
            return r.stdout.decode("utf-8", "replace").splitlines()[0][:200]

        return run

    rep.run("ffmpeg", tool(req["ffmpeg"]))
    rep.run("ffprobe", tool(req["ffprobe"]))

    def jax_cpu():
        import jax

        devs = [str(d) for d in jax.devices()]
        if any("cuda" in d.lower() or "gpu" in d.lower() for d in devs):
            raise RuntimeError(f"GPU JAX found: {devs}")
        return devs

    rep.run("JAX is CPU-only (MediaPipe dependency)", jax_cpu)

    def cuda_visible():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return {"torch_cuda": torch.version.cuda, "devices": torch.cuda.device_count(), "arch_list": torch.cuda.get_arch_list()}

    rep.run("CUDA visible to torch", cuda_visible)

    def attention():
        tbdub_patches.ensure_upstream_on_path(up)
        from diffsynth.models import tbdub_dit as d

        flags = {k: bool(getattr(d, k, False)) for k in ("FLASH_ATTN_3_AVAILABLE", "FLASH_ATTN_2_AVAILABLE", "SAGE_ATTN_AVAILABLE")}
        return {"flags": flags, "backend": "torch_sdpa" if not any(flags.values()) else [k for k, v in flags.items() if v][0]}

    rep.run("attention backend upstream selects", attention)

    if deep:

        def hashes():
            bad = {}
            for rel, digest in MODEL_SHA256.items():
                got = _sha(models / rel)
                if got != digest:
                    bad[rel] = got
            if bad:
                raise RuntimeError(f"sha256 mismatch: {bad}")
            return {"files": len(MODEL_SHA256)}

        rep.run("model files (sha256, pinned revisions)", hashes)

        def headers():
            tbdub_patches.ensure_upstream_on_path(up)
            from diffsynth.configs import MODEL_CONFIGS
            from diffsynth.core.loader import hash_model_file
            from diffsynth.core.vram.initialization import skip_model_initialization
            from diffsynth.models.model_loader import ModelPool

            tbdub_patches.install_reader()
            out = {}
            for rel, name in (("tbdub_student.safetensors", "dit"), ("Wan2.2_VAE.safetensors", "vae")):
                p = str(models / rel)
                h = hash_model_file(p)
                cfg = next((c for c in MODEL_CONFIGS if c["model_hash"] == h), None)
                if cfg is None:
                    raise RuntimeError(f"{rel}: unknown model hash {h}")
                cls = ModelPool().import_model_class(cfg["model_class"])
                with skip_model_initialization():
                    m = cls(**(cfg.get("extra_kwargs") or {}))
                entries, _meta, _ = tbdub_patches.read_header(p)
                prefix = "model." if name == "vae" else ""
                expected = {k: list(v.shape) for k, v in m.state_dict().items()}
                got = {prefix + k: e["shape"] for k, e in entries.items()}
                missing, unexpected = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))
                mismatch = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
                dtypes = sorted({e["dtype"] for e in entries.values()})
                if missing or unexpected or mismatch or dtypes != ["BF16"]:
                    raise RuntimeError(f"{rel}: missing {missing[:3]}, unexpected {unexpected[:3]}, shape mismatch {mismatch[:3]}, dtypes {dtypes}")
                out[name] = {"class": cfg["model_class"].rsplit(".", 1)[-1], "tensors": len(entries), "dtypes": dtypes}
            out["dit"]["audio_proj_in"] = tbdub_patches.check_audio_proj_dim(str(models / "tbdub_student.safetensors"))
            return out

        rep.run("weights match the model classes (keys, shapes, BF16)", headers)

        def prompt():
            import torch

            t = torch.load(str(models / "null_prompt_emb.pt"), map_location="cpu", weights_only=True)
            if list(t.shape) != [1, 512, 4096]:
                raise RuntimeError(f"unexpected shape {list(t.shape)}")
            return {"shape": list(t.shape), "dtype": str(t.dtype)}

        rep.run("prompt embedding (weights_only)", prompt)

        def landmarker():
            tbdub_patches.model_asset_buffer_options()
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models / "face_landmarker.task"), delegate=mp_python.BaseOptions.Delegate.CPU),
                num_faces=1,
            )
            with vision.FaceLandmarker.create_from_options(opts):
                pass
            return "loaded on CPU (model passed as bytes, patch P3)"

        rep.run("MediaPipe face landmarker", landmarker)

        def kernels():
            import torch
            import torch.nn.functional as F
            from torch.nn.attention import SDPBackend, sdpa_kernel

            a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            err = float(((a @ a).float() - a.float() @ a.float()).abs().max())
            q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
            backends = {}
            for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)):
                try:
                    with sdpa_kernel([be]):
                        F.scaled_dot_product_attention(q, q, q)
                    torch.cuda.synchronize()
                    backends[name] = "ok"
                except Exception as exc:  # noqa: BLE001
                    backends[name] = f"unavailable ({type(exc).__name__})"
            return {
                "device": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "bf16_matmul_max_abs_err": err,
                "sdpa": backends,
            }

        rep.run("GPU kernels (BF16 matmul, SDPA)", kernels)

    fails = [c for c in rep.checks if c["status"] == "fail"]
    out = {"overall": "fail" if fails else "pass", "deep": deep, "checks": rep.checks, "patches_available": tbdub_patches.PATCHES}
    (job_dir / "doctor.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
