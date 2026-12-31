# MAGI-2 on Windows · where the time went

[日本語](README.ja.md) · [Project](../README.md) · [Try the SSD router](../ssd_router/README.md) · [Measurements and prompt](windows.json)

The original model stays on one SSD. A second drive supplies a subset of its weights. The two GPUs cooperate on each video. The most useful change in the repeated test was to remove an extra copy on the way to the GPUs and change when transfers were submitted.

![Storage path and all three paired timings](flow.png)

## Repeated two-drive comparison

| Time through MP4, seconds | Existing dual GPU (A) | Revised transfer path (B) |
|---|---:|---:|
| Pair 1 | 387.75 | 374.84 |
| Pair 2 | 383.53 | 374.41 |
| Pair 3 | 385.40 | 376.22 |
| Median | **385.40** | **374.84** |

A and B both used two Gen4 SSDs and the same native INT8 kernels. Run order was A1, B1, A2, B2, A3, B3. The difference of medians was 10.56 s (2.74%). The median paired saving was 9.18 s. Three pairs on a single prompt are a small sample.

| Median per render | A | B |
|---|---:|---:|
| Preparation | 14.48 s | 14.51 s |
| Sampling | 363.40 s | 352.53 s |
| Mean step time, steps 2–16 | 20.834 s | 20.116 s |
| Combined effective reads, steps 2–16 | 6.76 GB/s | 7.00 GB/s |
| Extra host copies after secondary reads | 957.71 GB | 1.48 GB |
| Accumulated wait before transfer submission, slower GPU | 40.39 s | 34.39 s |

The 956 GB reduction counts data copied in RAM over many iterations. It measures neither disk traffic saved nor memory capacity required. Timers can overlap.

1. B gives each SSD a queue and issues transfers asynchronously per GPU. When possible the secondary fills an aligned host transfer buffer directly. A late request must finish writing before the primary reuses that range.
2. The renderer rechecks elapsed time on a monotonic clock. Its limits were 100 ms overall and 55 ms for an 8 MiB part. Multiple requests can switch together. Switch counts were 0/0/10 for A and 5/12/5 for B. These are routing events, not independent SSD failures.
3. B also deferred automatic generation-2 garbage collection during inference. The individual contributions were not isolated. Media error counters stayed at 60 during these six runs. The later fusion trial below triggered a different warning.

## Splitting one clip across GPUs

The [Atomic native code](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/tree/60fdb0195c8472b31000d41ad75df84dba3e19aa/native) informed the Windows Q4 path. Each GPU expands weights to INT8 and quantizes activations by row on its own CUDA stream. The [FITQ design](https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ/commit/da6b1816d42fdc1d7fc9e09e691c752b838a9abf) informed the head assignment.

- 31 streamed MoE layers split their 16 heads evenly. Five resident layers put 7 heads on GPU 0 and 9 on GPU 1. GPU 0 also carries shared work. An earlier 8/8 resident split failed a 512 MiB allocation on GPU 0. The asymmetric split held 14.92 / 19.18 GiB of resident weights and completed all 9,216 head executions (36 × 16 × 16).
- In an earlier, separate kernel test, layer 7, one head and 30,767 tokens, the six-trial CUDA event medians were 16.54 → 6.72 ms and 17.15 → 6.80 ms. Relative L2 error versus the previous rounded BF16 result was 0.976% / 1.092%. Moving to INT8 **changed** the picture (mean luma SSIM 0.8974 on 65 frames). Matching hashes below are against the INT8 reference only.

## Single-drive follow-ups

These used the KC3000 alone. During a separate two-drive fusion experiment the A4000 SMART temperature warning time increased. The monitor stopped both runs, after 7 and 15 steps. Neither is counted as a complete render. Keep health monitoring enabled. Only use healthy drives for new tests.

| Change | Baseline | Candidate | Completed renders per setting |
|---|---:|---:|---:|
| Fused normalization, position, residual and attention operations | 479.89 s | 463.56 s | 1 |
| Prefetch one resident layer ahead, on top of fusion | 466.23 s | 465.46 s | 1 |
| Eagerly preload five after text encoding, same control | 466.23 s | 520.49 s | 1 |

The startup test adapted the idea from [Flyingfish #1064](https://github.com/GreatV/flyingfish/pull/1064) to W4A8. It overlapped buffer allocation with the next layer read and released startup workers before streaming. Time to the first streamed layer fell from **24.86 to 22.17 s** (median of one full and two startup-only trials per setting). The resident phase including compute fell from 11.41 to 8.64 s. A 0.77 s difference across two full renders is inconclusive. Eager preloading left 126 cached heads instead of 164 and drive reads rose from 2,393 to 2,763 GB. Two attempts to start five reads during text encoding timed out during status checks after step one and are excluded.

## Separate Windows reader test

[PR #12](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/12) affects buffered CPU reads when file mapping fails. To reproduce it with Python and CPU PyTorch, provide trusted checkouts of [the baseline](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/a79a0ca5eb4339a11a14d3ae09f01cd1c369d10e) and [the patch](https://github.com/tamayanaohito/MAGI-2-ComfyUI/tree/a79e83ba126ac46769c5db90d87b7fdfaa09add7).

```sh
python benchmarks/buffered.py PATH_BEFORE PATH_AFTER
```

The script forces a mapping failure for one warm 64 MiB tensor. Two sets of ten reads per version gave median times of 25.97 → 10.45 ms and 18.87 → 10.17 ms. Peak traced Python allocations during a separate read fell from 67,109,873 to 1,292 bytes in both sets. The direct I/O renderer above bypasses this fallback.

## Recheck the evidence

Windows, Ryzen 9 9950X, 128 GB RAM, ASUS and ZOTAC RTX 5090 32 GB at 400 W each, Kingston KC3000 and HIKSEMI A4000. W4A8, 896 × 512, 5 s requested, 65 frames at 12.5 fps (5.20 s), batch 1, Euler 16 steps, top-k 8, seed 12292026, no approximate cache. Each run used a fresh process. Timing starts immediately before importing Torch and ends at MP4 completion. It excludes preflight and post-run checks. OS caches were left intact.

```sh
python benchmarks/check.py
# Optional, with original output files available locally
python benchmarks/check.py --outputs PATH_TO_ONE_RUN
```

[windows.json](windows.json) contains the settings, prompt and selected measurements for 11 complete renders. All 11 passed full FFmpeg decode and matched the same SHA-256 values for the complete MP4 and the raw tensor payloads (conditioning, video and audio latents, RGB and PCM). The default command compares recorded digests. The optional command reads `clip.mp4` and `condition`, `video_lat`, `audio_lat`, `rgb`, `pcm` files with the `.safetensors` extension, skipping their headers. The files themselves and the machine-specific renderer are not distributed here.

Fields use seconds for timings, decimal GB for byte counts and GiB for minimum available RAM and commit headroom. `late` counts switches, `stall` measures the slower side's cumulative CPU wait and `directGB` counts secondary data read into the transfer buffer. `boundary` is measured from worker startup to layer 7 and `phase` starts at layer 0. For the portable adapter's different deadline policy and file checks see the [setup guide](../ssd_router/README.md).
