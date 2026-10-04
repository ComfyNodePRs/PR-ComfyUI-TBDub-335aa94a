"""Run-time patches applied by this integration to the pinned upstream TBDub checkout.

The upstream files are not edited; every change below is applied in memory by the runtime scripts
(``tbdub_job.py``, ``tbdub_doctor.py``) and by ``tools/official_reference.py`` and is listed in each
job report. Not editing the upstream files is not the same as not changing the computation: P4 changes
the decoded output (not bit-identical), and for P1-P3 only what is stated below was checked.

P1  Weight reader (Windows commit). ``safetensors`` 0.7 ``safe_open`` maps the whole file copy-on-write
    on Windows; for the 12.6 GB Student checkpoint that adds about 11.8 GiB to the system commit charge
    for as long as the file is open (measured). ``StreamingSafeOpen`` is a minimal stand-in for
    ``safe_open(path, framework="pt", device=...)`` that parses the safetensors header and reads each
    tensor with ordinary file reads. Checked: same bytes as ``safetensors`` for every tensor of the VAE file, and the
    DiT header layout; only how the bytes are read differs.
P2  Memory mode ``stream``: the DiT is loaded with DiffSynth's own "disk" VRAM management, so the BF16
    weights of every layer are read from the checkpoint right before the layer runs and freed after it.
    The VAE and HuBERT stay on the GPU. ``resident`` is the upstream default (everything on the GPU).
    Checked: every parameter is read from the checkpoint, and the one DiT call that was compared was bit-identical
    to an independent block-by-block evaluation; a whole stream job was not compared with a resident job.
P3  MediaPipe on Windows: MediaPipe 0.10.21 cannot open an absolute ``model_asset_path`` on Windows
    ("Unable to open file at .../site-packages/E:\\..."). The official worker subprocess is started as
    ``tbdub_mediapipe_worker.py``, which passes the same model file as ``model_asset_buffer`` and then
    runs the official ``_preprocess_video_in_process`` unchanged (same model bytes; not compared with another OS).
P4  ``decode_mode=frame_chunks`` (opt-in): the VAE decoder's causal 3D convolutions run one output frame per
    call. This changes the decoded output (not bit-identical); see ``install_decoder_conv_chunks`` and
    docs/MEMORY.md for what was measured.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

MEMORY_MODES = ("stream", "resident")
PATCHES = {
    "P1": "safetensors weights read with plain file reads instead of a copy-on-write file mapping (same bytes)",
    "P2": "memory_mode=stream: DiT layers read from the checkpoint right before use (DiffSynth disk VRAM management; the DiT key "
    "converter returns the identity for DiskMap's name table, valid because proj_in has 4096 inputs, checked from the header); "
    "VAE and HuBERT resident",
    "P3": "MediaPipe worker passes face_landmarker.task as model_asset_buffer (absolute model paths fail on Windows with MediaPipe 0.10.21)",
    "P4": "decode_mode=frame_chunks (opt-in): the VAE decoder's causal 3D convolutions run one output frame per call (about half "
    "the decode memory); changes the output, NOT bit-identical to the original decoder: on seeded random latents at 256x256 and 320x320 "
    "the max |diff| on the clamped [-1, 1] output was 0.018-0.031 (about 2.2-4.0 levels on a 0-255 scale before the uint8 cast), "
    "mean about 0.0008 (about 0.1 level); not measured at 512x512 or on real-video latents",
}
DECODE_MODES = ("official", "frame_chunks")
MEDIAPIPE_WORKER = Path(__file__).resolve().parent / "tbdub_mediapipe_worker.py"
MAX_HEADER_BYTES = 100 * 1024 * 1024


def _torch_dtypes():
    import torch

    table = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for name, attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
        if hasattr(torch, attr):
            table[name] = getattr(torch, attr)
    return table


class _Slice:
    def __init__(self, entry: dict):
        self._entry = entry

    def get_shape(self) -> list[int]:
        return list(self._entry["shape"])

    def get_dtype(self) -> str:
        return self._entry["dtype"]


def read_header(path: str | os.PathLike) -> tuple[dict, dict | None, int]:
    """(entries, metadata, data_offset) of a safetensors file, with every entry checked against the file size."""
    import torch

    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > MAX_HEADER_BYTES or 8 + n > size:
            raise ValueError(f"{path}: invalid safetensors header length {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not an object")
    meta = header.pop("__metadata__", None)
    dtypes = _torch_dtypes()
    base = 8 + n
    for name, e in header.items():
        if not isinstance(e, dict) or e.get("dtype") not in dtypes:
            raise ValueError(f"{path}: tensor {name!r} has an unsupported dtype {e.get('dtype') if isinstance(e, dict) else e!r}")
        shape, offs = e.get("shape"), e.get("data_offsets")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise ValueError(f"{path}: tensor {name!r} has an invalid shape")
        if not isinstance(offs, list) or len(offs) != 2 or not all(isinstance(o, int) for o in offs) or not 0 <= offs[0] <= offs[1]:
            raise ValueError(f"{path}: tensor {name!r} has invalid data offsets")
        numel = 1
        for d in shape:
            numel *= d
        itemsize = torch.empty((), dtype=dtypes[e["dtype"]]).element_size()
        if offs[1] - offs[0] != numel * itemsize or base + offs[1] > size:
            raise ValueError(f"{path}: tensor {name!r} does not fit its byte range")
    return header, meta, base


class StreamingSafeOpen:
    """Stand-in for ``safetensors.safe_open(path, framework="pt", device=...)`` without a file mapping (P1).

    Supports what DiffSynth uses: ``keys()``, ``metadata()``, ``get_slice(k).get_shape()``, ``get_tensor(k)``
    and use as a context manager. Tensors are read into fresh CPU memory and moved to ``device``.
    """

    def __init__(self, filename, framework: str = "pt", device="cpu"):
        if framework != "pt":
            raise ValueError("StreamingSafeOpen supports framework='pt' only")
        import torch

        self._torch = torch
        self._path = str(filename)
        self._device = torch.device(device if not isinstance(device, int) else f"cuda:{device}")
        self._entries, self._meta, self._base = read_header(self._path)
        self._dtypes = _torch_dtypes()
        self._f = open(self._path, "rb", buffering=0)  # noqa: SIM115 - closed in close()/__del__

    def keys(self) -> list[str]:
        return sorted(self._entries)

    def metadata(self):
        return self._meta

    def get_slice(self, name: str) -> _Slice:
        return _Slice(self._entries[name])

    def get_tensor(self, name: str):
        torch = self._torch
        e = self._entries[name]
        t = torch.empty(e["shape"], dtype=self._dtypes[e["dtype"]])
        start, end = e["data_offsets"]
        if end > start:
            view = memoryview(t.reshape(-1).view(torch.uint8).numpy())
            self._f.seek(self._base + start)
            done = 0
            while done < end - start:
                got = self._f.readinto(view[done:])
                if not got:
                    raise OSError(f"{self._path}: unexpected end of file while reading {name!r}")
                done += got
        if self._device.type != "cpu":
            t = t.to(self._device)
        return t

    def close(self) -> None:
        f, self._f = getattr(self, "_f", None), None
        if f is not None:
            f.close()

    def __deepcopy__(self, memo):
        # DiffSynth's disk mode deep-copies wrapped modules (which reference their DiskMap and its readers) on
        # every call; a read-only file reader is shared, not copied.
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def install_reader() -> list[str]:
    """P1: route DiffSynth's safetensors access (model hashing, DiskMap, plain loads) through StreamingSafeOpen."""
    import diffsynth.core.loader.file as loader_file
    import diffsynth.core.vram.disk_map as disk_map

    patched = []
    for mod in (loader_file, disk_map):
        if getattr(mod, "safe_open", None) is not StreamingSafeOpen:
            mod.safe_open = StreamingSafeOpen
            patched.append(mod.__name__)
    return patched


def vram_configs(memory_mode: str, device: str) -> tuple[dict, dict]:
    """(DiT, VAE) VRAM configs. ``resident`` equals the official build_pipeline without --cpu-offload."""
    import torch

    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {MEMORY_MODES}")
    bf16 = torch.bfloat16
    resident = {
        "offload_dtype": bf16,
        "offload_device": device,
        "onload_dtype": bf16,
        "onload_device": device,
        "preparing_dtype": bf16,
        "preparing_device": device,
        "computation_dtype": bf16,
        "computation_device": device,
    }
    if memory_mode == "resident":
        return dict(resident), dict(resident)
    stream = dict(resident)
    for k in ("offload", "onload", "preparing"):
        stream[f"{k}_dtype"] = "disk"
        stream[f"{k}_device"] = "disk"
    return stream, dict(resident)


def check_audio_proj_dim(dit_checkpoint: str) -> list[int]:
    """The upstream DiT converter re-initialises ``audio_embedding.proj_in`` with random values when its input
    dimension is not 4096 (a legacy checkpoint layout). Refuse such a file instead (checked from the header)."""
    entries, _meta, _base = read_header(dit_checkpoint)
    e = entries.get("audio_embedding.proj_in.weight")
    if e is None or len(e["shape"]) != 2 or e["shape"][1] != 4096:
        raise ValueError(f"{Path(dit_checkpoint).name}: audio_embedding.proj_in.weight has shape {e and e['shape']}, expected [*, 4096]")
    return list(e["shape"])


def install_stream_converter() -> bool:
    """P2 detail: in DiffSynth's disk mode, ``DiskMap.fetch_rename_dict`` calls the model's state-dict converter on a
    table of *names* (``{name: name}``) to learn the key mapping. ``TBDubDiTStateDictConverter`` reads ``.shape`` of
    ``audio_embedding.proj_in.weight`` and fails on a string. With a 4096-input checkpoint (checked by
    ``check_audio_proj_dim`` before loading) the converter is the identity, so for a name table the identity is
    returned; tensor dicts still go through the original converter."""
    import diffsynth.utils.state_dict_converters.tbdub_dit as conv_mod

    original = conv_mod.TBDubDiTStateDictConverter
    if getattr(original, "_tbdub_patched", False):
        return False

    def converter(state_dict):
        names = list(state_dict)
        if names and all(isinstance(state_dict[n], str) for n in names):
            return {n: state_dict[n] for n in names}
        return original(state_dict)

    converter._tbdub_patched = True
    converter._tbdub_original = original
    conv_mod.TBDubDiTStateDictConverter = converter
    # AutoWrappedModule.load_from_disk(copy_module=True) deep-copies the module, including the DiskMap that every
    # wrapped layer references; the DiskMap (read-only access to the checkpoint) is shared instead of copied.
    import diffsynth.core.vram.disk_map as disk_map

    disk_map.DiskMap.__deepcopy__ = lambda self, memo: self
    return True


def build_pipeline(inference_module, args, memory_mode: str):
    """The official ``inference.build_pipeline`` with a per-model VRAM config (P2). Same models, same order,
    same HuBERT dtype handling and the same ``weights_only`` load of the prompt embedding."""
    import torch
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.tbdub import TBDubPipeline

    if getattr(args, "cpu_offload", False):
        raise ValueError("--cpu-offload is not used by this integration; choose memory_mode resident or stream")
    inference_module.require_paths([*args.dit_checkpoint, args.vae_checkpoint, args.prompt_embedding, args.hubert_checkpoint])
    for path in args.dit_checkpoint:
        check_audio_proj_dim(path)
    if memory_mode == "stream":
        install_stream_converter()
    dit_cfg, vae_cfg = vram_configs(memory_mode, args.device)
    pipeline = TBDubPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[ModelConfig(path=args.dit_checkpoint, **dit_cfg), ModelConfig(path=args.vae_checkpoint, **vae_cfg)],
        args=args,
        hubert_ckpt_path=args.hubert_checkpoint,
    )
    if memory_mode == "stream":
        pipeline._tbdub_stream_buffers = load_stream_buffers(pipeline.dit, args.dit_checkpoint, args.device)
    pipeline.hubert_processor.to(dtype=torch.float32)
    prompt_embedding = torch.load(args.prompt_embedding, map_location=args.device, weights_only=True)
    return pipeline, prompt_embedding


def checkpoint_key(root, name: str) -> str:
    """Checkpoint key of a (possibly wrapped) module attribute: drop the ``module`` path segments that DiffSynth's
    AutoWrapped* wrappers insert (``audio_embedding.module.layers.0...`` -> ``audio_embedding.layers.0...``)."""
    from diffsynth.core.vram.layers import AutoWrappedModule

    parts = name.split(".")
    out, mod = [], root
    for i, part in enumerate(parts):
        if i == len(parts) - 1:
            out.append(part)
            break
        if part == "module" and isinstance(mod, AutoWrappedModule):
            mod = mod.module
            continue
        out.append(part)
        mod = getattr(mod, part) if not part.isdigit() else mod[int(part)]
    return ".".join(out)


def load_stream_buffers(dit, checkpoint_paths, device) -> list[str]:
    """P2 detail: DiffSynth's disk mode streams *parameters* only. The Student checkpoint also stores four
    persistent buffers (``audio_embedding.layers.*.pos_embed.pe``, BF16) whose values differ from the values the
    module computes at construction. Resident loading assigns the checkpoint values (``load_state_dict``); here the
    same checkpoint tensors are assigned on the compute device, so both modes use identical buffers."""
    names = [n for n, _ in dit.named_buffers()]
    persistent = set(dit.state_dict().keys())
    loaded = []
    readers = [StreamingSafeOpen(p, device="cpu") for p in checkpoint_paths]
    try:
        for name in names:
            if name not in persistent:
                continue
            key = checkpoint_key(dit, name)
            src = next((r for r in readers if key in r._entries), None)
            if src is None:
                raise ValueError(f"buffer {key} is not in the DiT checkpoint")
            mod_name, _, leaf = name.rpartition(".")
            mod = dit.get_submodule(mod_name)
            mod._buffers[leaf] = src.get_tensor(key).to(device)
            loaded.append(name)
    finally:
        for r in readers:
            r.close()
    dit._tbdub_loaded_buffers = tuple(loaded)
    return loaded


def dit_weight_coverage(dit) -> dict:
    """Gate (a) for stream mode: every DiT parameter must be either loaded on the compute device or owned by a
    disk-offloaded wrapper that reads it from the checkpoint. Parameters that keep construction values are listed."""
    from diffsynth.core.vram.layers import AutoWrappedLinear, AutoWrappedModule, AutoWrappedNonRecurseModule

    covered: set[str] = set()
    for mname, mod in dit.named_modules():
        prefix = f"{mname}." if mname else ""
        if isinstance(mod, AutoWrappedLinear) and getattr(mod, "disk_offload", False):
            covered.update(f"{prefix}{n}" for n, _ in mod.named_parameters(recurse=False))
        elif isinstance(mod, AutoWrappedNonRecurseModule) and getattr(mod, "disk_offload", False):
            covered.update(f"{prefix}module.{n}" for n in mod.required_params)
        elif isinstance(mod, AutoWrappedModule) and getattr(mod, "disk_offload", False):
            covered.update(f"{prefix}module.{n}" for n in mod.required_params)
    params = dict(dit.named_parameters())
    not_covered = sorted(n for n in params if n not in covered)
    non_meta = sorted(n for n, p in params.items() if p.device.type != "meta")
    persistent = set(dit.state_dict().keys())
    buffers = {n: b for n, b in dit.named_buffers() if n in persistent}
    loaded = set(getattr(dit, "_tbdub_loaded_buffers", ()))
    return {
        "parameters": len(params),
        "disk_backed": len(covered & set(params)),
        "not_disk_backed": not_covered[:50],
        "not_disk_backed_count": len(not_covered),
        "non_meta_parameters": non_meta[:50],
        "non_meta_count": len(non_meta),
        "persistent_buffers": {n: {"device": str(b.device), "dtype": str(b.dtype).replace("torch.", "")} for n, b in buffers.items()},
        "buffers_from_checkpoint": sorted(loaded & set(buffers)),
        "buffers_not_from_checkpoint": sorted(set(buffers) - loaded),
    }


def install_decoder_conv_chunks(vae, frames_per_call: int = 1) -> int:
    """P4 (decode memory): in the Wan2.2 VAE *decoder*, every causal 3D convolution is evaluated for at most
    ``frames_per_call`` output frames per call and the outputs are concatenated along time. A temporal convolution
    with stride 1 computes output frame j only from padded input frames j..j+kt-1, so the slices are the same
    mathematical operation, but the floating-point result is not: on the reference machine (torch 2.9.0+cu128, RTX 5090)
    the decoded output was NOT bit-identical to the original decoder (tools/verify_decode_chunks.py; numbers in
    docs/MEMORY.md). The peak memory of the convolution (which dominates the final decode) shrinks with the number of
    frames per call. Returns the number of patched convolutions."""
    import torch
    import torch.nn.functional as F
    from diffsynth.models.wan_video_vae import CausalConv3d

    if frames_per_call < 1:
        raise ValueError("frames_per_call must be >= 1")
    patched = 0
    for root in (vae.model.decoder,):
        for mod in root.modules():
            if type(mod) is not CausalConv3d or getattr(mod, "_tbdub_chunked", False):
                continue
            if mod.stride[0] != 1 or mod.dilation[0] != 1:
                raise ValueError(f"unexpected temporal stride/dilation in {mod}")

            def forward(x, cache_x=None, _m=mod, _n=frames_per_call):
                padding = list(_m._padding)
                if cache_x is not None and _m._padding[4] > 0:
                    cache_x = cache_x.to(x.device)
                    x = torch.cat([cache_x, x], dim=2)
                    padding[4] -= cache_x.shape[2]
                x = F.pad(x, padding)
                kt = _m.kernel_size[0]
                t_out = x.shape[2] - kt + 1
                if t_out <= _n:
                    return torch.nn.Conv3d.forward(_m, x)
                outs = [torch.nn.Conv3d.forward(_m, x[:, :, s : s + min(_n, t_out - s) + kt - 1]) for s in range(0, t_out, _n)]
                return torch.cat(outs, dim=2)

            mod.forward = forward
            mod._tbdub_chunked = True
            patched += 1
    return patched


def install_mediapipe_worker(preprocessing_mediapipe_module) -> str:
    """P3: the official ``preprocess_video_with_mediapipe`` starts ``[sys.executable, -X faulthandler,
    <this module's __file__>, --worker, ...]``; pointing ``__file__`` at the shim starts the shim with the
    same arguments. The shim needs the upstream directory, passed through TBDUB_UPSTREAM_DIR."""
    up = Path(preprocessing_mediapipe_module.__file__).resolve().parent
    if preprocessing_mediapipe_module.__file__ != str(MEDIAPIPE_WORKER):
        os.environ["TBDUB_UPSTREAM_DIR"] = str(up)
        preprocessing_mediapipe_module.__file__ = str(MEDIAPIPE_WORKER)
    return str(MEDIAPIPE_WORKER)


def model_asset_buffer_options():
    """Patch mediapipe.tasks.python.BaseOptions so that ``model_asset_path`` is read into ``model_asset_buffer``."""
    from mediapipe.tasks import python as mp_python

    original = mp_python.BaseOptions
    if getattr(original, "_tbdub_patched", False):
        return original

    def base_options(*args, model_asset_path=None, model_asset_buffer=None, **kwargs):
        if model_asset_path is not None and model_asset_buffer is None:
            with open(model_asset_path, "rb") as f:
                model_asset_buffer = f.read()
            model_asset_path = None
        return original(*args, model_asset_path=model_asset_path, model_asset_buffer=model_asset_buffer, **kwargs)

    base_options._tbdub_patched = True
    base_options.Delegate = original.Delegate
    mp_python.BaseOptions = base_options
    return base_options


def ensure_upstream_on_path(upstream_dir: str | os.PathLike) -> Path:
    up = Path(upstream_dir).resolve()
    if str(up) not in sys.path:
        sys.path.insert(0, str(up))
    return up
