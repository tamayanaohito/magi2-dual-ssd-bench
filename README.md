# MAGI-2 on Windows with two SSDs and two RTX 5090s

**English** · [日本語](README.ja.md)　|　Overview · [Combined results](COMBINED.md) · [GPU scheduling](DUAL-GPU.md) · [SSD fallback](STALLS.md) · [Setup](RUN.md)

[Adaptive routing and measurements](ssd_router/ADAPTIVE.md) explains how to move new requests toward either drive as read times change.

## Does calibration speed up a dual-GPU render?

**We kept the existing reader on this system.** The calibrated build took 56.98 seconds longer at the median (14.6%) for a five-second request. SHA-256 matched across all six renders for the 65 RGB frames, PCM audio and MP4.

| Seconds through MP4 export | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Existing partial replica | 437.13 | 390.28 | 352.08 | **390.28** |
| Calibrated full mirror | 441.67 | 449.62 | 447.26 | **447.26** |

Windows, Ryzen 9 9950X, 128 GB RAM, two RTX 5090s capped at 400 W each, a 2 TB KC3000 and a 4 TB A4000. Both GPUs shared one 896×512 render with 16 steps and the same seed. A 57 ms deadline selected with 4 MiB requests led to frequent timeouts in the 32 MiB renderer. Check the complete workload before switching. [Method and results](ssd_router/RESULTS.md#dual-gpu) · [Six runs in CSV](ssd_router/render.csv)

## Earlier GPU transfer comparison

**One 5-second request finished in 6 min 15 s at the median.** Both GPUs worked on the same clip. Filling the transfer buffers directly, separating the SSD queues and changing how the host scheduled transfers cut the median from **385.40 to 374.84 seconds**. All six MP4s matched byte for byte for this prompt and seed.

![Two SSDs feed RAM and two GPUs. The revised render was quicker in each of three pairs.](benchmarks/flow.png)

- **Try two drives, even with one GPU.** The [standalone SSD router](ssd_router/README.md) keeps the original weights intact. Test it with a synthetic tensor first. The new `--readinto` mode is optional.
- **Inspect the measurements.** The [Windows report](benchmarks/README.md) includes the prompt, timing boundaries, one-drive experiments, checksums and a script to recompute the medians. The timed system used a custom dual-GPU renderer. The standalone router and the earlier runner below do not reproduce that entire stack.
- **Integrate a reader.** [Merged hook #5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/5) · [Sampler API #11](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/11) · [Windows buffered fallback #12](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/12). These are independent of the six render timings.

## Earlier benchmark and reference runner

This series used different arithmetic. Compare the rows within each series. The earlier sample and hashes belong to this section.

[Original measurements](results.json)

**A 5-second video in 7 min 48 s** (468.14 s) using two 32 GB RTX 5090s capped at 400 W each, two NVMe drives and a 128 GiB host. The two cards process the same frames together. If the secondary SSD exceeds a 240 ms wait, the primary can supply the same blocks. All configurations below produced the same MP4 for this scene.

| GPUs | SSD reads | Through MP4 | Completed runs |
|---|---|---:|---:|
| 1 | Primary only | 810.64 s | 1 |
| 2 | Parallel, split7 | 456.15 s | 3, median |
| 2 | Parallel with fallback, split7 | 468.14 s | 3, median |

The 42.2% time reduction compares the first and last **complete configurations**. Scheduling and cache sizes also changed. All 12 timeouts occurred in the first step of the third run with fallback enabled. See [all six timings and the limits of the comparison](COMBINED.md).

![GPU and SSD parallelism on the same clip, single setup versus combined setup](combined.en.png)

## Separating the effects

**Two RTX 5090s, one video.** Changing storage alone cut elapsed time from 718.53 to 589.05 s in one pair of trials. [Tuning the two-GPU schedule](DUAL-GPU.md) then brought the median to 456.15 s.

**[One RTX 5090](STALLS.md).** One SSD took 810.64 s. Adding a second SSD increased that to 980.30 s when some reads stalled. Allowing the first SSD to take over after a 240 ms wait brought the time to **674.65 s**. One run per mode, identical MP4. See [the per-step chart](stages.svg) and [commands](RUN.md).

When the weights outgrow RAM and VRAM, the same tensors can be read from storage on every denoising step. I kept the full model on SSD A and copied alternating 32 MiB blocks of the busiest tensors to SSD B. Both drives fill different parts of the same buffer concurrently. No RAID, repartitioning or changes to the original weights.

![Selected blocks from two NVMe drives fill one ordered buffer](storage.svg)

## The storage experiment

Same Windows PC, two RTX 5090s at 400 W each, same early GPU schedule (`mapped`). Only the source of the reads changed. One completed run per setting.

| Source | Sampling | Through MP4 | Volume reads A / B during sampling |
|---|---:|---:|---:|
| A only | 698.0 s | 718.53 s | 2.27 / <0.01 TB |
| A + B | 565.2 s | **589.05 s** | 1.34 / 0.93 TB |

**129.47 seconds saved (18.0% less elapsed time).** The total read volume was similar. SSD B handled about 41% of it. Windows volume counters include background activity. Read volume is per render, while the extra disk space required is only **108 GiB**. The result is specific to this workload. Sharing a PCIe uplink, slow drives, thermal limits and a compute-bound renderer can erase the gain.

The SSD reader works upstream of the GPU. The portable example uses only Python. [See the one-GPU chart](STALLS.md) for the fallback results. The Windows video benchmark targets RTX 5090 hardware. I have no video speed numbers for other cards. Start with one drive and measure complete renders before adopting this method.

## Try the idea without the model

Python 3.11+ · no CUDA or third-party packages. Run `python -B test_ssd.py` from the checkout. The test compares 3,240 byte ranges, including empty and unaligned requests, against an ordinary file. For an experiment with your own immutable file of at least 64 MiB, choose an unused destination on another physical disk.

```python
from ssd_pair import Reader, build

source = "C:/data/weights.bin"
sidecar = "D:/scratch/weights.even"
build(source, sidecar)  # once, needs about half the source size
with Reader(source, sidecar) as reader:
    buf = bytearray(64 << 20)
    print(reader.readinto(0, buf))  # bytes read from A and B
    with open(source, "rb") as f:
        assert buf == f.read(len(buf))
```

[ssd_pair.py](ssd_pair.py) verifies the inputs on open. Keep the same reader for many reads. This buffered example illustrates the mapping and may hit the OS page cache. The measured MAGI-2 code uses [magi29stripe.py](magi29stripe.py), a separate, version-checked Windows direct I/O adapter. It shares the engine's 12-worker pool, writes into pinned host memory, and redirects only mapped whole chunks. Unmapped regions stay on A. The adapter depends on a specific upstream worker layout. Do not disable the version checks.

## What stayed fixed

Windows, Ryzen 9 9950X, 128 GiB RAM, Kingston KC3000 and HS-SSD-A4000 on separate Gen4 NVMe drives. One red sailboat prompt, seed 12292026, 896×512, 5 s requested (65 frames at 12.5 fps), Euler 16 steps, W4A8, top-k 8, batch 1, no approximate cache. Each timing starts inside a fresh worker before importing PyTorch and ends after MP4 saving. This includes text encoding, denoising, decoding, diagnostic tensor writes and muxing. Setup, model verification and sidecar creation are outside the timer. No cold OS or compiler cache guarantee.

All 14 original runs in [results.json](results.json) have identical SHA-256 records for conditioning, video and audio latents, decoded RGB, PCM and the MP4. This is an exact check for **one input and software stack**. Other prompts, drivers and encoders need independent checks. [verify.py](verify.py) checks the sample and archived records locally. With a run directory it rehashes the actual tensors and encoded file.

## Credits and terms

Built on [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2) and [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/b4bcd825858a268a3f9359c14ba0524e35359a82). Thanks to [hibalos](https://github.com/hibalos/magi2-single-gpu-bench) and the [community optimization discussion](https://www.reddit.com/r/StableDiffusion/comments/1yvv0qt/magi2_optimizations_already_halved_generation/) for the single-GPU benchmarking context.

Experimental, **non-commercial use only** under the [MAGI Model Community License](LICENSE). See [NOTICE](NOTICE) and the applicable checkpoint terms. Changes made here include Qwen hidden-state selection, W4A8 residency and grouping in `dual.patch` and `rows.patch`, plus separate I/O, attention, scheduling and verification modules. No weights are distributed. This project is independent of the original authors.
