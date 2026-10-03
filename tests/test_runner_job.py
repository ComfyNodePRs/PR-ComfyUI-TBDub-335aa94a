"""Pure functions of the runtime scripts (no torch model, no upstream code): job validation, WAV header, upstream
manifest check, length plan semantics, the safetensors reader (patch P1)."""

from __future__ import annotations

import copy
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "runtime"))
import tbdub_job as tj  # noqa: E402
import tbdub_patches as tp  # noqa: E402

from tbdub_comfy import client  # noqa: E402
from tbdub_comfy.config import parse_runtime  # noqa: E402


def _job_dir(tmp_path, **over):
    rt = parse_runtime(
        "t",
        {
            "python": sys.executable,
            "upstream_dir": str(tmp_path / "u"),
            "models_dir": str(tmp_path / "m"),
            "ffmpeg": str(tmp_path / "ffmpeg"),
            "ffprobe": str(tmp_path / "ffprobe"),
            "jobs_dir": str(tmp_path / "jobs"),
        },
    )
    job_id, job_dir = client.new_job_dir(rt)
    (job_dir / "source.mp4").write_bytes(b"\0" * 100)
    client.save_wav_float32(np.zeros((1, 24000), np.float32), 24000, job_dir / tj.DRIVING, 20)
    job = client.make_job(rt, job_id, "source.mp4", action="generate", face_mode="full_frame")
    job.update(over)
    (job_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return job_dir


def test_client_job_is_accepted_by_the_runner(tmp_path):
    job = tj.load_job(_job_dir(tmp_path) / "job.json")
    assert job["decode_mode"] == "official" and job["memory_mode"] == "stream" and job["seed"] == 42


@pytest.mark.parametrize(
    "over, msg",
    [
        ({"shell": True}, "unknown"),
        ({"source": "../x.mp4"}, "source"),
        ({"source": "source.exe"}, "source"),
        ({"face_mode": "auto"}, "face_mode"),
        ({"memory_mode": "offload"}, "memory_mode"),
        ({"decode_mode": "tiled"}, "decode_mode"),
        ({"seed": -1}, "seed"),
        ({"fps_policy": "header_only"}, "fps_policy"),
        ({"multiple_faces": "all"}, "multiple_faces"),
        ({"env": {"HF_TOKEN": "x"}}, "not allowed"),
        ({"ffmpeg": "ffmpeg"}, "absolute"),
        ({"limits": {"max_seconds": 1}}, "limits"),
        ({"capture_latents": "yes"}, "capture_latents"),
    ],
)
def test_runner_rejects_bad_jobs(tmp_path, over, msg):
    with pytest.raises(tj.JobError, match=msg):
        tj.load_job(_job_dir(tmp_path, **over) / "job.json")


def test_runner_rejects_a_foreign_job_dir(tmp_path):
    d = _job_dir(tmp_path)
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    job["job_id"] = "job-other-000000"
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    with pytest.raises(tj.JobError, match="own job directory"):
        tj.load_job(d / "job.json")


def test_source_size_limit(tmp_path):
    d = _job_dir(tmp_path)
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    job["limits"]["max_source_bytes"] = 10
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    with pytest.raises(tj.JobError, match="accepts up to 10"):
        tj.load_job(d / "job.json")


def test_wav_seconds_reads_the_client_wav(tmp_path):
    p = tmp_path / "a.wav"
    client.save_wav_float32(np.zeros((2, 36000), np.float32), 24000, p, 20)
    assert tj.wav_seconds(p) == pytest.approx(1.5)
    pcm = np.zeros(16000, np.int16).tobytes()
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36 + len(pcm))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", len(pcm))
    )
    p.write_bytes(hdr + pcm)
    assert tj.wav_seconds(p) == pytest.approx(1.0)
    p.write_bytes(b"not a wav file at all")
    with pytest.raises(tj.JobError):
        tj.wav_seconds(p)


def test_client_audio_limits(tmp_path):
    with pytest.raises(ValueError, match="up to 5 s"):
        client.save_wav_float32(np.zeros((1, 24000 * 6), np.float32), 24000, tmp_path / "a.wav", 5)
    with pytest.raises(ValueError, match="NaN"):
        a = np.zeros((1, 24000), np.float32)
        a[0, 5] = np.nan
        client.save_wav_float32(a, 24000, tmp_path / "a.wav", 5)
    with pytest.raises(ValueError, match="at least"):
        client.save_wav_float32(np.zeros((1, 100), np.float32), 24000, tmp_path / "a.wav", 5)


def test_upstream_manifest_check(tmp_path):
    man = tj.upstream_manifest()
    assert man["commit"] == "19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3" and "inference.py" in man["files"]
    with pytest.raises(tj.JobError, match="missing"):
        tj.check_upstream(tmp_path)


class _VU:
    """The official helpers' arithmetic (video_utils.get_total_length / get_audio_length) for a given sample count."""

    def __init__(self, samples16k):
        self.n = samples16k

    def get_audio_length(self, _p):
        return int(self.n / 16000 * 25)

    def get_total_length(self, _p, clip_num_frames=77, motion_num_frames=5):
        import math

        f = int(math.ceil(self.n / 16000 * 25))
        if f <= clip_num_frames:
            return clip_num_frames
        return clip_num_frames + int(math.ceil((f - clip_num_frames) / (clip_num_frames - motion_num_frames))) * (clip_num_frames - motion_num_frames)


def _sample(n):
    return SimpleNamespace(reference_video=[None] * n)


def test_length_plan_matches_the_official_arithmetic():
    job = {"start_frame": 0, "allow_pingpong": False}
    p = tj.length_plan(_VU(int(5.06 * 16000)), _sample(150), job, Path("a.wav"))
    assert (p["output_frames"], p["clips"], p["reference_frames_needed"], p["pingpong_frames_in_output"]) == (126, 2, 144, 0)
    p = tj.length_plan(_VU(int(1.99 * 16000)), _sample(234), job, Path("a.wav"))
    assert (p["output_frames"], p["clips"], p["clip_grid_length"]) == (49, 1, 77)  # floor(1.99 * 25) = 49
    with pytest.raises(tj.JobError, match="ping-pong"):
        tj.length_plan(_VU(int(7.4 * 16000)), _sample(100), job, Path("a.wav"))
    p = tj.length_plan(_VU(int(7.4 * 16000)), _sample(100), {"start_frame": 0, "allow_pingpong": True}, Path("a.wav"))
    assert p["pingpong_frames_in_output"] == 85
    with pytest.raises(tj.JobError, match="start_frame"):
        tj.length_plan(_VU(16000), _sample(10), {"start_frame": 10, "allow_pingpong": False}, Path("a.wav"))


def _write_safetensors(path: Path, tensors: dict, meta: dict | None = None):
    """Minimal safetensors writer (little-endian, contiguous) for the reader test."""
    header, blobs, off = {}, [], 0
    dt = {np.float32: "F32", np.float16: "F16", np.int64: "I64", np.uint8: "U8"}
    for name, arr in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt[arr.dtype.type], "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    if meta:
        header["__metadata__"] = meta
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_streaming_reader_returns_the_exact_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    tensors = {
        "a.weight": rng.standard_normal((3, 5)).astype(np.float32),
        "b": rng.integers(0, 9, (4,)).astype(np.int64),
        "c.scalar": np.array(1.5, np.float16),
        "d.empty": np.zeros((0, 3), np.float32),
    }
    p = tmp_path / "w.safetensors"
    _write_safetensors(p, tensors, {"variant": "test"})
    r = tp.StreamingSafeOpen(p)
    assert r.keys() == sorted(tensors) and r.metadata() == {"variant": "test"}
    for k, v in tensors.items():
        t = r.get_tensor(k)
        assert tuple(t.shape) == v.shape and np.array_equal(t.numpy(), v)
        assert r.get_slice(k).get_shape() == list(v.shape)
    assert copy.deepcopy(r) is r  # shared, never copied (DiffSynth deep-copies wrapped modules)
    r.close()
    try:
        from safetensors.torch import load_file
    except ImportError:
        return
    ref = load_file(str(p))
    r = tp.StreamingSafeOpen(p)
    for k in tensors:
        assert torch.equal(ref[k], r.get_tensor(k))


def test_streaming_reader_rejects_broken_files(tmp_path):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(struct.pack("<Q", 10**12) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        tp.read_header(p)
    h = json.dumps({"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}).encode()
    p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * 8)
    with pytest.raises(ValueError, match="byte range"):
        tp.read_header(p)


def test_patches_are_documented():
    assert set(tp.PATCHES) == {"P1", "P2", "P3", "P4"}
    assert "NOT bit-identical" in tp.PATCHES["P4"]
    assert tp.DECODE_MODES == ("official", "frame_chunks") and tp.MEMORY_MODES == ("stream", "resident")
