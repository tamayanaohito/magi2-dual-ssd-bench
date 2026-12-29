# Splitting a single MAGI-2 video across two RTX 5090s

[Combined results](COMBINED.md) · [Storage experiment](README.md) · [Run commands](RUN.md) · [Output](sample.mp4) · [Original trials](results.json)

**What changed after the second SSD was already in use?** Both profiles below used two RTX 5090s (32 GB, 400 W each), the same two Gen4 SSDs, 128 GiB RAM and the same video settings. Each run generated one clip.

Windows on a Ryzen 9 9950X and ASRock X870 Taichi Creator. The 400 W figure is the **power limit per card**. C was a CPU-connected Kingston KC3000 2 TB with DRAM. D was a chipset-connected HIKSEMI A4000 4 TB without DRAM. Both linked at PCIe 4.0 ×4. These runs used ordinary parallel reads. Separate fallback tests cover [one GPU](STALLS.md) and [two GPUs](COMBINED.md).

The workload was MAGI-2 W4A8 with top-k 8, Euler 16 steps, 896×512, 65 frames at 12.5 fps, seed 12292026, and no approximate cache. Each timing includes fresh worker startup through MP4 saving, including diagnostic writes. It excludes replica preparation. The OS and compiler caches were not cleared.

| Schedule | Through MP4 | Sampling only |
|---|---:|---:|
| Early mapped profile, two SSDs | 589.05 s | 565.19 s |
| split7, run 1 | 558.91 s | 535.87 s |
| split7, run 2 | 452.11 s | 429.22 s |
| split7, run 3 | 456.15 s | 431.44 s |

**456.15 s median** (7 min 36 s), 22.6% less elapsed time than the one early mapped trial. The first split7 run had a 153 s first step versus ~50–52 s in the other two. All three are included. These are **scheduling and residency changes with two GPUs already present**. Do not attribute this percentage to adding hardware. The 300 s target remains open.

## What each device does

1. [Attention](magi29heads.py) divides 64 query heads into two groups of 32, each paired with four KV heads. It concatenates results in original order.
2. [The MoE pipeline](magi31pipe.py) assigns independent whole heads to the two devices. After the initial cache fill, it requests some RAM-resident heads earlier. Per-head device assignment stays fixed.
3. A transfer thread and an eight-slot ring overlap reads, host-to-device transfers and computation. CUDA events guard buffer reuse. This profile also changes the FFN token chunk from 1,024 to 8,192.
4. [The reduction](magi29fixed.py) combines the same top eight expert contributions in a fixed order. No skipped steps, interpolated frames or approximate activation cache.

In trial 3, peak PyTorch allocations were 23.46 and 24.04 GiB. Host weight cache was about 89.64 GiB at close. These figures exclude driver overhead and other allocations. The 14 archived MP4, RGB and PCM hashes match the original reference for this one prompt and seed.

## 日本語

同じ動画1本を5090×2で処理する実験です。GPUもSSDも2台のまま、初期版589.05秒から、処理の分担・転送順・キャッシュ配置を変更した版で中央値456.15秒になりました。初回が遅かった回も含みます。SSD並列化の短縮分はこの比較に含みません。5分の目標には届いていません。
