"""Runtime registry validation and the memory guard (fixed snapshots, no real memory pressure)."""

from __future__ import annotations

import json
import sys

import pytest
from conftest import make_runtime

from tbdub_comfy import memory
from tbdub_comfy.config import ConfigError, load_runtimes, parse_runtime


def _base(tmp_path, **over):
    a = str(tmp_path / "abs")
    d = {"python": sys.executable, "upstream_dir": a + "/u", "models_dir": a + "/m", "ffmpeg": a + "/ffmpeg", "ffprobe": a + "/ffprobe"}
    d.update(over)
    return d


def test_minimal_runtime_defaults(tmp_path):
    rt = parse_runtime("win", _base(tmp_path))
    assert rt.kind == "native" and rt.memory_mode == "stream" and rt.timeout_minutes == 60
    assert rt.limits == {"max_seconds": 20, "max_source_pixels": 1920 * 1080, "max_source_frames": 750, "max_source_bytes": 1024**3}


@pytest.mark.parametrize(
    "over, msg",
    [
        ({"python": "relative/python"}, "absolute"),
        ({"upstream_dir": "C:/x/../y" if sys.platform == "win32" else "/x/../y"}, "'..'"),
        ({"kind": "wsl"}, "native"),
        ({"shell": "cmd"}, "unknown keys"),
        ({"env": {"HF_TOKEN": "x"}}, "not allowed"),
        ({"env": {"PATH": "x"}}, "not allowed"),
        ({"memory_mode": "offload"}, "memory_mode"),
        ({"limits": {"max_seconds": 0}}, "max_seconds"),
        ({"limits": {"max_minutes": 3}}, "may only contain"),
        ({"timeout_minutes": True}, "timeout_minutes"),
        ({"memory_guard": {"stop_commit_pct": 120}}, "stop_commit_pct"),
        ({"memory_guard": {"unknown": 1}}, "unknown keys"),
    ],
)
def test_runtime_validation(tmp_path, over, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_runtime("x", _base(tmp_path, **over))


def test_load_runtimes(tmp_path):
    assert load_runtimes(tmp_path / "missing.json") == {}
    p = tmp_path / "tbdub.runtimes.json"
    p.write_text(json.dumps({"schema_version": 1, "runtimes": {"a": _base(tmp_path)}}), encoding="utf-8")
    assert list(load_runtimes(p)) == ["a"]
    p.write_text(json.dumps({"schema_version": 2, "runtimes": {}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="schema_version"):
        load_runtimes(p)
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot read"):
        load_runtimes(p)


def _snap(commit, limit=93.28, avail=24.0, measurable=True):
    return {
        "measurable": measurable,
        "commit_gib": commit,
        "commit_limit_gib": limit,
        "commit_pct": 100 * commit / limit,
        "available_gib": avail,
        "commit_enforced": True,
        "t": 0.0,
    }


def test_check_start_rule():
    cfg = memory.settings({})
    # stop level 95 % of 93.28 = 88.62; minus the 2 GiB margin = 86.62
    assert memory.check_start(_snap(70.0), cfg, 16.0)[0] is True
    ok, why = memory.check_start(_snap(71.4), cfg, 15.3)
    assert ok is False and "86.6" in why and "more free commit" in why
    assert memory.check_start(_snap(60.0, avail=7.0), cfg, 1.0)[0] is False  # physical memory checked separately
    assert memory.check_start(_snap(0, measurable=False), cfg, 1.0)[0] is False  # unknown is never "unlimited"
    assert memory.check_start(_snap(0, measurable=False), memory.settings({"enabled": False}), 1.0)[0] is True


def test_sustained_pressure_needs_five_seconds():
    p = memory.SustainedPressure(memory.settings({}))
    high = dict(_snap(90.0), commit_pct=96.0)
    low = dict(_snap(80.0))
    assert p.update({**high, "t": 0.0}) is False
    assert p.update({**high, "t": 4.0}) is False
    assert p.update({**low, "t": 4.5}) is False  # one sample below the stop level restarts the timer
    assert p.update({**high, "t": 5.0}) is False
    assert p.update({**high, "t": 10.1}) is True
    assert p.peak_commit_gib == 90.0


def test_decoded_frames_follow_the_student_clip_grid():
    # first clip: 20 latent frames; each further clip adds 18 (2 are the motion latents) -> (T-1)*4+1 frames
    assert memory.decoded_frames(49) == 77
    assert memory.decoded_frames(72) == 77
    assert memory.decoded_frames(73) == 149
    assert memory.decoded_frames(126) == 149
    assert memory.decoded_frames(185) == 221


def test_predictions_track_the_measurements():
    """Measured on the reference machine (docs/MEMORY.md): process peaks 13.68 GiB (cropped 4.1 s, HuBERT kept) and
    12.98 GiB (full frame 1280x720, 5.06 s, HuBERT released). The prediction must stay at or above them."""
    p = memory.predict_job_gib("stream", "frame_chunks", 126, 1280, 720, 150, True)
    assert 12.98 <= p["peak_gib"] <= 12.98 + 1.0
    assert p["stages"]["final_decode"] == p["peak_gib"]
    official = memory.predict_job_gib("stream", "official", 126, 1280, 720, 150, True)
    assert official["peak_gib"] > p["peak_gib"] + 6
    resident = memory.predict_job_gib("resident", "frame_chunks", 126, 1280, 720, 150, True)
    assert resident["peak_gib"] > p["peak_gib"] + 10


def test_fake_runtime_helper_is_valid(tmp_path):
    rt = make_runtime(tmp_path)
    assert rt.memory_guard == {"enabled": False}
