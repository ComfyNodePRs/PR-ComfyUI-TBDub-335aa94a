"""Real subprocesses with the fake runner: success, failure, memory refusal, cancel, timeout, process tree, environment."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest
from conftest import make_runtime, make_video, speech_like

from tbdub_comfy import client
from tbdub_comfy.process import IS_WINDOWS, ProcessTree


def _alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:  # noqa: BLE001
        return False


def _wait_gone(pids, seconds=15):
    t = time.time()
    while time.time() - t < seconds:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "source clip ü.mp4", frames=60, w=320, h=240, with_audio=True)


def test_generate_full_frame_success(tmp_path, fake_runner, video):
    rt = make_runtime(tmp_path, "ok")
    seen = []
    out = client.generate(rt, str(video), speech_like(1.5, 24000, 2), 24000, on_progress=lambda d, t: seen.append((d, t)))
    assert out.video.is_file() and out.video.parent == out.job_dir
    assert out.result["verify"]["video"]["frames"] == 37  # floor(1.5 * 25)
    assert seen and seen[-1] == (1, 1)
    host = out.result["host"]
    assert host["audio"]["channels"] == 2 and host["video"]["materialized"] == "file copy"
    assert (out.job_dir / "source.mp4").read_bytes() == video.read_bytes()  # the source is copied byte for byte
    import av

    with av.open(str(out.video)) as c:
        assert len(c.streams.audio) == 1 and len(c.streams.video) == 1
        assert (c.streams.video[0].codec_context.width, c.streams.video[0].codec_context.height) == (320, 240)
        assert sum(1 for _ in c.decode(video=0)) == 37


def test_cropped_output_is_512(tmp_path, fake_runner, video):
    out = client.generate(make_runtime(tmp_path, "ok"), str(video), speech_like(1.0), 24000, face_mode="cropped", decode_mode="frame_chunks")
    assert out.result["verify"]["video"]["width"] == 512 and out.result["decode_mode"] == "frame_chunks"


def test_preprocess_preview(tmp_path, fake_runner, video):
    out = client.preprocess(make_runtime(tmp_path, "ok"), str(video))
    assert out.video.name == client.PREVIEW and out.result["faces"]["frames"] == 60


def test_runtime_failure_is_reported(tmp_path, fake_runner, video):
    with pytest.raises(client.RuntimeJobError, match="simulated runtime failure"):
        client.generate(make_runtime(tmp_path, "fail"), str(video), speech_like(1.0), 24000)


def test_memory_refusal_from_the_runtime(tmp_path, fake_runner, video):
    with pytest.raises(client.MemoryRefused, match="simulated"):
        client.generate(make_runtime(tmp_path, "memory"), str(video), speech_like(1.0), 24000)


def test_memory_refusal_before_launch(tmp_path, fake_runner, video, monkeypatch):
    rt = make_runtime(tmp_path, "ok", memory_guard={})
    monkeypatch.setattr(
        client.memory,
        "snapshot",
        lambda: {
            "measurable": True,
            "commit_gib": 86.0,
            "commit_limit_gib": 93.28,
            "commit_pct": 92.2,
            "available_gib": 20.0,
            "commit_enforced": True,
            "t": 0.0,
        },
    )
    with pytest.raises(client.MemoryRefused, match="not started"):
        client.generate(rt, str(video), speech_like(1.0), 24000)
    job_dir = max(client.jobs_root(rt).iterdir(), key=lambda p: p.stat().st_mtime)
    assert not (job_dir / "events.jsonl").exists()  # nothing was launched


def test_input_limits_before_launch(tmp_path, fake_runner, video):
    rt = make_runtime(tmp_path, "ok", limits={"max_seconds": 2, "max_source_bytes": 1024})
    with pytest.raises(ValueError, match="up to 1024"):
        client.generate(rt, str(video), speech_like(1.0), 24000)
    rt = make_runtime(tmp_path, "ok", limits={"max_seconds": 2})
    with pytest.raises(ValueError, match="up to 2 s"):
        client.generate(rt, str(video), speech_like(2.5), 24000)


def test_cancel_stops_the_whole_tree(tmp_path, fake_runner, video):
    rt = make_runtime(tmp_path, "hang")
    calls = {"n": 0}

    def interrupted():
        calls["n"] += 1
        return calls["n"] > 8

    with pytest.raises(client.JobCancelled):
        client.generate(rt, str(video), speech_like(1.0), 24000, interrupted=interrupted)
    job_dir = max(client.jobs_root(rt).iterdir(), key=lambda p: p.stat().st_mtime)
    stop = json.loads((job_dir / "stop_report.json").read_text(encoding="utf-8"))
    assert stop["active_after"] == 0 and stop["graceful"] is True
    assert _wait_gone([int((job_dir / "grandchild.pid").read_text())]), "grandchild survived"


def test_timeout_stops_the_tree(tmp_path, fake_runner, video):
    rt = make_runtime(tmp_path, "hang")
    with pytest.raises(client.JobTimeout):
        client.generate(rt, str(video), speech_like(1.0), 24000, timeout_s=3)
    job_dir = max(client.jobs_root(rt).iterdir(), key=lambda p: p.stat().st_mtime)
    assert json.loads((job_dir / "stop_report.json").read_text(encoding="utf-8"))["active_after"] == 0
    assert _wait_gone([int((job_dir / "grandchild.pid").read_text())])


def test_sustained_memory_pressure_stops_the_job(tmp_path, fake_runner, video, monkeypatch):
    rt = make_runtime(tmp_path, "hang", memory_guard={"stop_sustain_seconds": 1.0, "min_available_gib": 0.0})
    state = {"t": 0.0}

    def snap():
        state["t"] += 0.6
        return {
            "measurable": True,
            "commit_gib": 90.0,
            "commit_limit_gib": 93.28,
            "commit_pct": 96.5,
            "available_gib": 10.0,
            "commit_enforced": True,
            "t": state["t"],
        }

    monkeypatch.setattr(client, "_admit", lambda *a, **k: {"decision": "test"})
    monkeypatch.setattr(client.memory, "snapshot", snap)
    with pytest.raises(client.MemoryRefused, match="stopped this TBDub job"):
        client.generate(rt, str(video), speech_like(1.0), 24000)
    job_dir = max(client.jobs_root(rt).iterdir(), key=lambda p: p.stat().st_mtime)
    for _ in range(100):
        if (job_dir / "grandchild.pid").exists():
            break
        time.sleep(0.05)
    if (job_dir / "grandchild.pid").exists():
        assert _wait_gone([int((job_dir / "grandchild.pid").read_text())])


def test_child_env_is_allowlisted(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secretsecretsecretsecretsecret")
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    env = client.child_env(tmp_path, sys.executable)
    assert not any("TOKEN" in k for k in env)
    assert env["TEMP"].startswith(str(tmp_path)) and env["HOME"].startswith(str(tmp_path))
    if IS_WINDOWS:
        assert env["USERPROFILE"].startswith(str(tmp_path))


def test_redaction():
    text = client.redact("error: token=abc123 hf_abcdefghijklmnopqrstuvwxyz0123 ghp_abcdefghijklmnopqrstuvwxyz0123")
    assert "abc123" not in text and "hf_abc" not in text and "ghp_abc" not in text


def test_job_dirs_stay_inside_the_root(tmp_path):
    rt = make_runtime(tmp_path, "ok")
    job_id, job_dir = client.new_job_dir(rt)
    assert job_dir.parent == client.jobs_root(rt) and job_dir.name == job_id


def test_process_tree_terminate_kills_grandchildren(tmp_path):
    code = (
        "import subprocess,sys,time,pathlib;"
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(600)']);"
        "pathlib.Path('gc.pid').write_text(str(p.pid));time.sleep(600)"
    )
    tree = ProcessTree([sys.executable, "-c", code], cwd=tmp_path, env=dict(os.environ), stdout=tmp_path / "o.log", stderr=tmp_path / "e.log")
    try:
        for _ in range(100):
            if (tmp_path / "gc.pid").exists():
                break
            time.sleep(0.1)
        gc = int((tmp_path / "gc.pid").read_text())
        assert _alive(gc)
        rep = tree.terminate()
        assert rep["active_after"] == 0
        assert _wait_gone([gc, tree.pid])
    finally:
        tree.close()
