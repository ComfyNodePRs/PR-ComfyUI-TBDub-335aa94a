"""Administrator-registered TBDub runtimes.

A workflow can only *name* a runtime (``runtime_id``). Everything that is executed - the runtime's Python, the
upstream checkout, the model folder, ffmpeg/ffprobe - comes from a local JSON file that the ComfyUI web API
cannot write to:

1. the path in the ``COMFYUI_TBDUB_CONFIG`` environment variable, else
2. ``<ComfyUI user directory>/tbdub.runtimes.json`` (a file at the root of the user directory, outside every
   per-user folder that the userdata API serves).

See ``examples/tbdub.runtimes.example.json`` and docs/SETUP.md.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_ENV = "COMFYUI_TBDUB_CONFIG"
CONFIG_FILENAME = "tbdub.runtimes.json"
SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 256 * 1024
MEMORY_MODES = ("stream", "resident")

# Settings forwarded into the runtime process (mirrors runtime/tbdub_job.py ENV_KEYS).
RUNTIME_ENV_KEYS = frozenset({"CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF"})
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_RUNTIME_KEYS = {
    "kind",
    "python",
    "upstream_dir",
    "models_dir",
    "ffmpeg",
    "ffprobe",
    "env",
    "timeout_minutes",
    "memory_mode",
    "limits",
    "jobs_dir",
    "description",
    "memory_guard",
}
LIMITS = {  # key: (default, minimum, maximum)
    "max_seconds": (20, 1, 120),  # driving speech length
    "max_source_pixels": (1920 * 1080, 64 * 64, 3840 * 2160),
    "max_source_frames": (750, 1, 25 * 600),  # 25 fps frames of the source video
    "max_source_bytes": (1024**3, 1024, 8 * 1024**3),
}
_GUARD_NUMBERS = {
    "stop_commit_pct": (10.0, 100.0),
    "stop_sustain_seconds": (0.5, 600.0),
    "margin_gib": (0.0, 1024.0),
    "min_available_gib": (0.0, 1024.0),
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Runtime:
    id: str
    kind: str  # "native": a separate Python environment on this machine
    python: str
    upstream_dir: str
    models_dir: str
    ffmpeg: str
    ffprobe: str
    env: dict = field(default_factory=dict)
    timeout_minutes: int = 60
    memory_mode: str = "stream"
    limits: dict = field(default_factory=dict)
    jobs_dir: str | None = None  # host path; default <ComfyUI temp>/tbdub
    description: str = ""
    memory_guard: dict = field(default_factory=dict)  # overrides of tbdub_comfy.memory.DEFAULTS


def _abs(value, what: str, rid: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 1024 or any(c in value for c in "\0\n\r"):
        raise ConfigError(f"runtime {rid!r}: {what} must be a non-empty path")
    p = Path(value)
    if not p.is_absolute():
        raise ConfigError(f"runtime {rid!r}: {what} must be an absolute path")
    if ".." in p.parts:
        raise ConfigError(f"runtime {rid!r}: {what} must not contain '..'")
    return value


def _int_in(v, lo, hi) -> bool:
    return not isinstance(v, bool) and isinstance(v, int) and lo <= v <= hi


def parse_runtime(rid: str, data: dict) -> Runtime:
    if not isinstance(rid, str) or not _ID_RE.fullmatch(rid):
        raise ConfigError(f"invalid runtime id {rid!r}")
    if not isinstance(data, dict):
        raise ConfigError(f"runtime {rid!r} must be an object")
    unknown = set(data) - _RUNTIME_KEYS
    if unknown:
        raise ConfigError(f"runtime {rid!r}: unknown keys {sorted(unknown)}")
    kind = data.get("kind", "native")
    if kind != "native":
        raise ConfigError(f"runtime {rid!r}: kind must be 'native' (a separate Python environment on this machine)")
    paths = {k: _abs(data.get(k), k, rid) for k in ("python", "upstream_dir", "models_dir", "ffmpeg", "ffprobe")}
    env = data.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ConfigError(f"runtime {rid!r}: env must map strings to strings")
    bad = sorted(set(env) - RUNTIME_ENV_KEYS)
    if bad:
        raise ConfigError(f"runtime {rid!r}: env keys not allowed: {bad} (allowed: {sorted(RUNTIME_ENV_KEYS)})")
    timeout = data.get("timeout_minutes", 60)
    if not _int_in(timeout, 1, 24 * 60):
        raise ConfigError(f"runtime {rid!r}: timeout_minutes must be an integer in [1, 1440]")
    mode = data.get("memory_mode", "stream")
    if mode not in MEMORY_MODES:
        raise ConfigError(f"runtime {rid!r}: memory_mode must be one of {list(MEMORY_MODES)}")
    lim_in = data.get("limits", {})
    if not isinstance(lim_in, dict) or set(lim_in) - set(LIMITS):
        raise ConfigError(f"runtime {rid!r}: limits may only contain {sorted(LIMITS)}")
    limits = {}
    for k, (default, lo, hi) in LIMITS.items():
        v = lim_in.get(k, default)
        if not _int_in(v, lo, hi):
            raise ConfigError(f"runtime {rid!r}: limits.{k} must be an integer in [{lo}, {hi}]")
        limits[k] = v
    jobs_dir = data.get("jobs_dir")
    if jobs_dir is not None:
        jobs_dir = _abs(jobs_dir, "jobs_dir", rid)
    desc = data.get("description", "")
    if not isinstance(desc, str) or len(desc) > 500:
        raise ConfigError(f"runtime {rid!r}: description must be a short string")
    guard = data.get("memory_guard", {})
    if not isinstance(guard, dict):
        raise ConfigError(f"runtime {rid!r}: memory_guard must be an object")
    unknown = set(guard) - set(_GUARD_NUMBERS) - {"enabled"}
    if unknown:
        raise ConfigError(f"runtime {rid!r}: memory_guard: unknown keys {sorted(unknown)}")
    if "enabled" in guard and not isinstance(guard["enabled"], bool):
        raise ConfigError(f"runtime {rid!r}: memory_guard.enabled must be true or false")
    for k, (lo, hi) in _GUARD_NUMBERS.items():
        if k in guard:
            v = guard[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
                raise ConfigError(f"runtime {rid!r}: memory_guard.{k} must be a number in [{lo}, {hi}]")
    return Runtime(
        id=rid,
        kind=kind,
        env=dict(env),
        timeout_minutes=timeout,
        memory_mode=mode,
        limits=limits,
        jobs_dir=jobs_dir,
        description=desc,
        memory_guard={k: (float(v) if k != "enabled" else v) for k, v in guard.items()},
        **paths,
    )


def config_path() -> Path | None:
    explicit = os.environ.get(CONFIG_ENV)
    if explicit:
        return Path(explicit)
    try:
        import folder_paths
    except ImportError:
        return None
    return Path(folder_paths.get_user_directory()) / CONFIG_FILENAME


def load_runtimes(path: Path | None = None) -> dict[str, Runtime]:
    """Return {} when no config file exists; raise ConfigError for a broken one."""
    path = path or config_path()
    if path is None or not path.is_file():
        return {}
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ConfigError(f"{path.name} is larger than {MAX_CONFIG_BYTES} bytes")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("runtimes"), dict):
        raise ConfigError(f"{path.name} needs schema_version {SCHEMA_VERSION} and a 'runtimes' object")
    return {rid: parse_runtime(rid, rt) for rid, rt in data["runtimes"].items()}
