"""Against a real ComfyUI checkout on CPU: registration from an alias folder, validation, execution with the fake
runner, VIDEO/AUDIO types, interrupts."""

from __future__ import annotations

import asyncio
import json
import sys

import numpy as np
import pytest
from conftest import FAKE_JOB, REPO_ROOT, av_probe, make_runtime, make_video, speech_like

pytestmark = pytest.mark.comfy
NODE_IDS = ("TBDubRuntime", "TBDubPreprocess", "TBDubGenerate", "TBDubDoctor")


def _mod(comfyui):
    return sys.modules[comfyui["nodes"].NODE_CLASS_MAPPINGS["TBDubGenerate"].__module__]


def _use_fake(mod, rt, monkeypatch):
    # ComfyUI imported its own copy of the package (from the alias folder); point that copy at the fake runner
    monkeypatch.setitem(mod.client.RUNTIME_SCRIPTS, mod.client.JOB_SCRIPT, FAKE_JOB)
    monkeypatch.setattr(mod.client, "probe_source", av_probe)
    monkeypatch.setattr(mod, "_resolve", lambda rid: rt)


def test_registered_from_alias_folder_without_heavy_imports(comfyui):
    mappings = comfyui["nodes"].NODE_CLASS_MAPPINGS
    for nid in NODE_IDS:
        assert nid in mappings
    for heavy in ("diffsynth", "inference", "mediapipe", "diffusers", "modelscope", "jax"):
        assert heavy not in sys.modules, heavy


def test_no_runtime_configured(comfyui, tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYUI_TBDUB_CONFIG", str(tmp_path / "missing.json"))
    mod = _mod(comfyui)
    assert mod.TBDubRuntime.INPUT_TYPES()["required"]["runtime_id"][0] == [mod.NO_RUNTIME]
    with pytest.raises(ValueError, match="not configured"):
        mod.TBDubRuntime().select(mod.NO_RUNTIME)
    out = mod.TBDubDoctor().check(mod.NO_RUNTIME, False)
    assert json.loads(out["result"][0])["overall"] == "fail"


def _rt_entry(tmp_path) -> dict:
    a = str(tmp_path / "abs")
    return {"python": sys.executable, "upstream_dir": a + "/u", "models_dir": a + "/m", "ffmpeg": a + "/ffmpeg", "ffprobe": a + "/ffprobe"}


def _write_inputs(video_name: str, audio_name: str) -> None:
    import struct

    import folder_paths

    inp = folder_paths.get_input_directory()
    make_video(__import__("pathlib").Path(inp) / video_name, frames=30)
    pcm = np.zeros(16000, np.int16).tobytes()
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", len(pcm))
    )
    with open(f"{inp}/{audio_name}", "wb") as f:
        f.write(hdr + pcm)


def test_shipped_api_workflows_validate(comfyui, runtimes_file, tmp_path):
    import execution

    _write_inputs("tbdub_example_video.mp4", "tbdub_example_speech.wav")
    runtimes_file({"windows-native": _rt_entry(tmp_path)})
    names = sorted(p.stem for p in (REPO_ROOT / "workflows" / "api").glob("*.json"))
    assert {"tbdub_dub_video", "tbdub_preprocess_preview", "tbdub_doctor"} <= set(names)
    for name in names:
        api = json.loads((REPO_ROOT / "workflows" / "api" / f"{name}.json").read_text(encoding="utf-8"))
        res = asyncio.run(execution.validate_prompt(f"p-{name}", api, None))
        assert res[0] is True and not res[3], (name, res)
    bad = json.loads((REPO_ROOT / "workflows" / "api" / "tbdub_dub_video.json").read_text(encoding="utf-8"))
    bad["3"]["inputs"]["decode_mode"] = "tiled"
    res = asyncio.run(execution.validate_prompt("p-bad", bad, None))
    assert res[0] is False or res[3]


def _audio(seconds=1.2, sr=24000, ch=1, batch=1):
    import torch

    w = torch.from_numpy(np.stack([speech_like(seconds, sr, ch)] * batch))
    return {"waveform": w, "sample_rate": sr}


def _video_input(tmp_path):
    from comfy_api.latest import InputImpl

    return InputImpl.VideoFromFile(str(make_video(tmp_path / "in ü.mp4", frames=40, w=320, h=240, with_audio=True)))


def test_generate_returns_video_with_the_new_audio(comfyui, tmp_path, monkeypatch):
    mod = _mod(comfyui)
    rt = make_runtime(tmp_path, "ok")
    _use_fake(mod, rt, monkeypatch)
    (runtime,) = mod.TBDubRuntime().select("fake", "stream", "frame_chunks")
    video, report = mod.TBDubGenerate().generate(runtime, _video_input(tmp_path), _audio(1.2, 48000, 2), "full_frame", 42)
    from comfy_api.latest import InputImpl

    assert isinstance(video, InputImpl.VideoFromFile)
    assert video.get_dimensions() == (320, 240)
    comps = video.get_components()
    assert comps.images.shape[0] == 30 and float(comps.frame_rate) == 25.0  # floor(1.2 * 25)
    assert comps.audio is not None and comps.audio["waveform"].shape[1] == 2  # the new speech, stereo as given
    rep = json.loads(report)
    assert rep["decode_mode"] == "frame_chunks" and rep["memory_mode"] == "stream"
    assert rep["host"]["audio"]["sample_rate"] == 48000


def test_rejects_batches_and_bad_inputs(comfyui, tmp_path, monkeypatch):
    mod = _mod(comfyui)
    _use_fake(mod, make_runtime(tmp_path, "ok"), monkeypatch)
    gen = mod.TBDubGenerate()
    rt = {"runtime_id": "fake", "memory_mode": None, "decode_mode": "official"}
    with pytest.raises(ValueError, match="one audio clip"):
        gen.generate(rt, _video_input(tmp_path), _audio(batch=2), "full_frame", 42)
    with pytest.raises(ValueError, match="connect a VIDEO"):
        gen.generate(rt, None, _audio(), "full_frame", 42)
    with pytest.raises(ValueError, match="connect a TBDub Runtime"):
        gen.generate({}, _video_input(tmp_path), _audio(), "full_frame", 42)


def test_interrupt_maps_to_comfy_interrupt(comfyui, tmp_path, monkeypatch):
    import comfy.model_management as mm

    mod = _mod(comfyui)
    rt = make_runtime(tmp_path, "hang")
    _use_fake(mod, rt, monkeypatch)
    calls = {"n": 0}

    def interrupted():
        calls["n"] += 1
        return calls["n"] > 6

    monkeypatch.setattr(mm, "processing_interrupted", interrupted)
    with pytest.raises(mm.InterruptProcessingException):
        mod.TBDubGenerate().generate({"runtime_id": "fake", "memory_mode": None, "decode_mode": "official"}, _video_input(tmp_path), _audio(), "full_frame", 42)
    job_dir = max((p for p in mod.client.jobs_root(rt).iterdir() if p.name.startswith("job-")), key=lambda p: p.stat().st_mtime)
    assert json.loads((job_dir / "stop_report.json").read_text(encoding="utf-8"))["active_after"] == 0
