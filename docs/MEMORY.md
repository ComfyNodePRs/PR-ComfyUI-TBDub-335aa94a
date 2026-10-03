# Memory

Everything here was measured on one machine: Windows 11, RTX 5090 32 GB, 64 GB RAM, Windows commit limit 93.3 GiB,
torch 2.9.0+cu128, with other applications holding about 70 GiB of commit. Raw records: [results/](results/).

## Why the Windows commit charge matters

On this machine CUDA allocations were charged to the Windows commit charge almost 1:1 (1/2/4 GiB of device memory:
+0.99/+1.96/+3.98 GiB of commit; the same with the `cudaMallocAsync` backend). The caching allocator's *reserved*
memory is what counts. A bare torch + CUDA context added 3.05 GiB. So a job can run out of system commit even when
"free RAM" and "free VRAM" both look large.

## The rule

A job starts only if

    commit now + predicted job commit  <=  95 % of the commit limit - 2 GiB margin,   and   available RAM >= 8 GiB

and it is stopped (its own process tree, nothing else) when the commit stays at or above 95 % for 5 s. The client
checks before launching; the runtime checks again after face preprocessing with the exact frame counts (subtracting
what its own process already holds). Values that cannot be measured refuse the start. The thresholds are settings
(`memory_guard`), the defaults are conservative for a 64 GB workstation.

## Where the memory goes (Student, 512x512)

| part | GiB | source |
| --- | ---: | --- |
| Python + imports + CUDA context | 3.3 | measured (process private bytes) |
| Student DiT, BF16 | 11.73 | checkpoint header (6.30 B parameters) |
| Wan2.2 VAE, BF16 | 1.31 | header |
| HuBERT large, FP32 | 1.18 | header |
| one DiT call (single branch, 10,240 tokens) | ~3.4 | measured, reserved |
| VAE encode of a 77-frame clip | ~3.9 | measured |
| final VAE decode, official | ~13-15 | VAE-only probes 3.3 GiB at 16x16 latents, 5.1 at 20x20 (constant in length); a full job passed 20.5 GiB before the guard stopped it |
| final VAE decode, `frame_chunks` (P4) | ~7.5 | two full jobs: 7.39 and 7.50 GiB over the loaded process |
| `safe_open` of the 12.6 GB Student file | +11.8 | measured: safetensors 0.7 maps the whole file copy-on-write on Windows (avoided by P1) |

The final decode runs one latent frame at a time with a causal cache, so its peak does not grow with the length;
what grows is the CPU side after it (decoded frames, the official colour correction's float64 arrays, the encoder
input: ~0.0145 GiB per output frame, plus pasted full frames in `full_frame` mode). The wrapper releases the
decoder's cached CUDA blocks before that CPU stage, and releases HuBERT after the first clip (the official loop
computes the HuBERT features once and reuses them); neither changes any value - the outputs were byte-identical
with and without.

## Modes

| memory_mode | DiT weights | job peak (measured / predicted) |
| --- | --- | --- |
| `stream` (default) | read from the checkpoint layer by layer for every DiT call (patch P2) | 13.0 GiB for the 5 s full-frame demo with `frame_chunks` |
| `resident` | on the GPU for the whole job (upstream default without `--cpu-offload`) | ~+11.7 GiB over `stream`; not run on the test machine |

| decode_mode | final decode | difference to the official decode |
| --- | --- | --- |
| `official` (default) | upstream | - (not run end to end on the test machine: ~20.5 GiB process peak) |
| `frame_chunks` | decoder 3D convolutions one output frame per call (patch P4) | not bit-identical: max 4/255, mean ~0.2/255 on decoded frames ([results/decode_memory_and_p4.json](results/decode_memory_and_p4.json)) |

`stream` was verified to compute exactly what the resident model computes: every DiT parameter comes from the
checkpoint (1241/1241 disk-backed, the four positional-encoding buffers loaded from the checkpoint), and one DiT call
was bit-identical to an independent block-by-block evaluation with plain modules ([results/stream_mode_gates.json](results/stream_mode_gates.json)).
It costs time: each DiT call reads 11.7 GiB from the checkpoint (~5.5 s per call here, 2 calls per clip).

The upstream `--cpu-offload` mode is not offered: it keeps host copies of the weights, which on Windows are commit
as well (~30 GiB here), so it does not help when commit is the limit.

## Predictions

`tbdub_comfy/memory.py::predict_job_gib` turns these numbers into a per-stage prediction (load, denoise, VAE encode,
final decode, after decode). Against the runs: 13.12 predicted vs 12.98 measured (full frame 5 s), 14.38 vs 13.68
(cropped 4.1 s, HuBERT not yet released). Every guarded attempt, including refusals and the one guard stop, is in
[results/gpu_attempts.json](results/gpu_attempts.json).
