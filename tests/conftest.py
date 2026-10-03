"""Test setup.

All tests here run on CPU without model weights, upstream code or ffmpeg. Tests marked ``comfy`` import a real
ComfyUI checkout given by ``COMFYUI_PATH`` and fail (not skip) when it is missing, so CI cannot pass by silently
skipping them; deselect them explicitly with ``-m "not comfy"``. Real-GPU checks are described in docs/TESTING.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
FAKE_RUNTIME = Path(__file__).resolve().parent / "fake_runtime"
FAKE_JOB = FAKE_RUNTIME / "fake_tbdub_job.py"

_COMFY_STATE: dict = {}


def _boot_comfy(tmp_root: Path):
    if _COMFY_STATE:
        return _COMFY_STATE
    path = os.environ.get("COMFYUI_PATH")
    if not path or not (Path(path) / "comfy").is_dir():
        pytest.fail("COMFYUI_PATH must point to a ComfyUI checkout for tests marked 'comfy'", pytrace=False)
    if path not in sys.path:
        sys.path.insert(0, path)
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    comfy.cli_args.args.disable_all_custom_nodes = False
    import folder_paths
    import nodes  # noqa: E402  (ComfyUI's nodes.py)

    for name in ("temp", "input", "output", "user"):
        (tmp_root / name).mkdir(parents=True, exist_ok=True)
    folder_paths.set_temp_directory(str(tmp_root / "temp"))
    folder_paths.set_input_directory(str(tmp_root / "input"))
    folder_paths.set_output_directory(str(tmp_root / "output"))
    folder_paths.set_user_directory(str(tmp_root / "user"))
    asyncio.run(nodes.init_builtin_extra_nodes())
    # install under a folder name that differs from the repository and the registry id
    alias = tmp_root / "custom_nodes" / "TBDub alias ü (test)"
    alias.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT, alias, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache", "_comfyui"))
    ok = asyncio.run(nodes.load_custom_node(str(alias)))
    if not ok:
        pytest.fail("ComfyUI failed to load the custom node package", pytrace=False)
    _COMFY_STATE.update(nodes=nodes, path=Path(path), alias=alias)
    return _COMFY_STATE


@pytest.fixture(scope="session")
def comfyui(tmp_path_factory):
    return _boot_comfy(tmp_path_factory.mktemp("comfy"))


def make_runtime(tmp_path: Path, mode: str = "ok", **over):
    """A 'native' runtime that runs the fake runner with this interpreter."""
    from tbdub_comfy.config import parse_runtime

    root = tmp_path / "rt root ü"
    data = {
        "kind": "native",
        "python": sys.executable,
        "upstream_dir": str(root / "upstream" / mode),
        "models_dir": str(root / "models"),
        "ffmpeg": str(root / "ffmpeg.exe"),
        "ffprobe": str(root / "ffprobe.exe"),
        "jobs_dir": str(tmp_path / "jobs dir 'quoted' ü"),
        "timeout_minutes": 5,
        "limits": {"max_seconds": 20},
        # CI machines are small: the guard logic is tested separately with fixed snapshots
        "memory_guard": {"enabled": False},
    }
    data.update(over)
    return parse_runtime(f"fake-{mode}", data)


def av_probe(rt, path: Path) -> dict:
    """PyAV stand-in for client.probe_source (CI machines may have no ffprobe)."""
    import av

    with av.open(str(path)) as c:
        v = c.streams.video[0]
        n = sum(1 for _ in c.decode(video=0))
        return {"width": v.codec_context.width, "height": v.codec_context.height, "frames": n, "avg_frame_rate": str(v.average_rate)}


@pytest.fixture
def fake_runner(monkeypatch):
    from tbdub_comfy import client

    monkeypatch.setitem(client.RUNTIME_SCRIPTS, client.JOB_SCRIPT, FAKE_JOB)
    monkeypatch.setattr(client, "probe_source", av_probe)
    return client


@pytest.fixture
def runtimes_file(tmp_path, monkeypatch):
    """Write a runtimes config and point COMFYUI_TBDUB_CONFIG at it."""

    def write(runtimes: dict) -> Path:
        p = tmp_path / "tbdub.runtimes.json"
        p.write_text(json.dumps({"schema_version": 1, "runtimes": runtimes}), encoding="utf-8")
        monkeypatch.setenv("COMFYUI_TBDUB_CONFIG", str(p))
        return p

    return write


def speech_like(seconds: float, sr: int = 24000, channels: int = 1):
    """A deterministic speech-band test signal (not speech; for plumbing tests only)."""
    import numpy as np

    t = np.arange(int(seconds * sr)) / sr
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    sig = (0.3 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.stack([sig * (1 - 0.2 * c) for c in range(channels)])


def make_video(path: Path, frames: int = 50, w: int = 320, h: int = 240, fps: int = 25, with_audio: bool = False) -> Path:
    """A small synthetic test video (moving gradient), optionally with a silent audio track."""
    import av
    import numpy as np

    with av.open(str(path), "w") as c:
        try:
            vs = c.add_stream("libx264", rate=fps)
        except Exception:  # noqa: BLE001
            vs = c.add_stream("mpeg4", rate=fps)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        a = c.add_stream("aac", rate=24000, layout="mono") if with_audio else None
        for i in range(frames):
            arr = np.zeros((h, w, 3), np.uint8)
            arr[..., 0] = (np.arange(w) + i * 3) % 255
            for p in vs.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        if a is not None:
            fr = av.AudioFrame.from_ndarray(np.zeros((1, 24000), np.float32), format="fltp", layout="mono")
            fr.sample_rate = 24000
            for p in a.encode(fr):
                c.mux(p)
            for p in a.encode():
                c.mux(p)
    return path


def pytest_configure(config):
    config.addinivalue_line("markers", "comfy: needs a ComfyUI checkout (COMFYUI_PATH)")
