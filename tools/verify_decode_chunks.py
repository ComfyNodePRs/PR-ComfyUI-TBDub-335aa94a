"""Measure whether patch P4 (decoder causal convolutions evaluated per output frame) reproduces the official decode
bit for bit, and how much memory it saves. Loads only the Wan2.2 VAE.

    <runtime python> tools/verify_decode_chunks.py --upstream-dir DIR --vae FILE --latents H W T [--seed 0] [--frames-per-call 1]
                                                   [--latents-file final_latents.safetensors] [--skip-official]

Decodes the same latents (seeded random, or a saved ``final_latents.safetensors``) with the official
``WanVideoVAE38.decode(..., tiled=False)`` and then with P4 installed, in that order, in one process; prints
equality, max abs difference and the CUDA peak of each. ``--skip-official`` decodes only with P4 (when the official
decode does not fit the memory budget)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-dir", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--latents", nargs=3, type=int, metavar=("H", "W", "T"))
    ap.add_argument("--latents-file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-per-call", type=int, default=1)
    ap.add_argument("--skip-official", action="store_true")
    ap.add_argument("--save-output")
    o = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
    import tbdub_patches

    tbdub_patches.ensure_upstream_on_path(o.upstream_dir)
    import torch

    tbdub_patches.install_reader()
    from diffsynth.configs import MODEL_CONFIGS
    from diffsynth.core.loader import hash_model_file
    from diffsynth.models.model_loader import ModelPool

    h = hash_model_file(o.vae)
    cfg = next(c for c in MODEL_CONFIGS if c["model_hash"] == h)
    _, vcfg = tbdub_patches.vram_configs("resident", "cuda")
    vae = ModelPool().load_model_file(cfg, o.vae, vcfg)
    for m in vae.modules():
        if hasattr(m, "onload"):
            m.onload()
    if o.latents_file:
        from safetensors.torch import load_file

        z = load_file(o.latents_file)["latents"].to("cuda")
    else:
        H, W, T = o.latents
        z = torch.randn((1, 48, T, H, W), generator=torch.Generator("cpu").manual_seed(o.seed)).to(dtype=torch.bfloat16, device="cuda")
    base = torch.cuda.memory_allocated()
    rec = {"latents": list(z.shape), "frames_per_call": o.frames_per_call}

    def run(tag):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        with torch.no_grad():
            y = vae.decode(z, device="cuda", tiled=False)
        torch.cuda.synchronize()
        y = y.detach().cpu()
        rec[tag] = {
            "seconds": round(time.perf_counter() - t, 2),
            "peak_alloc_over_weights_gib": round((torch.cuda.max_memory_allocated() - base) / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "sha256": hashlib.sha256(y.view(torch.int16).numpy().tobytes() if y.dtype == torch.bfloat16 else y.numpy().tobytes()).hexdigest(),
            "shape": list(y.shape),
            "dtype": str(y.dtype),
        }
        return y

    y0 = None if o.skip_official else run("official")
    rec["patched_convs"] = tbdub_patches.install_decoder_conv_chunks(vae, o.frames_per_call)
    y1 = run("chunked")
    if y0 is not None:
        d = (y0.float() - y1.float()).abs()
        rec["bit_exact"] = bool(torch.equal(y0, y1))
        rec["max_abs_diff"] = float(d.max())
        rec["mean_abs_diff"] = float(d.mean())
        rec["differing_elements"] = int((d > 0).sum())
    if o.save_output:
        from safetensors.torch import save_file

        save_file({"video": y1.contiguous()}, o.save_output)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
