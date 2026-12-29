# One MAGI-2 clip with two GPUs and two SSDs

[日本語](#日本語) · [Setup](RUN.md) · [Six records](split7-storage.json)

**468.14 seconds through MP4** with two RTX 5090s and parallel NVMe reads with fallback, median of three full renders. The earlier one-GPU, one-SSD reference took 810.64 seconds in one trial. That is 42.2% less elapsed time across the complete configurations, including GPU count, storage, scheduling and cache sizes. It cannot be credited to any one change.

## How the components work together

* [GPU work](DUAL-GPU.md) divides the attention work 32/32, assigns whole MoE heads to both devices and overlaps transfers with computation. One process produces one clip.
* [Storage](STALLS.md) keeps all weights on the primary drive. A second drive holds 108 GiB of selected 32 MiB blocks. With `bounded`, a worker that waits 240 ms for a replica retries those bytes on the primary. Late reads go to separate buffers.
* The primary SSD (C) is a [Kingston KC3000](https://www.kingston.com/en/ssd/kc3000-nvme-m2-solid-state-drive) 2 TB with DRAM on a CPU port. The secondary SSD (D) is a [HIKSEMI A4000](https://www.hiksemitech.com/cn/homepage/products/consumerssd/a4000.html) 4 TB without DRAM on a chipset port. Both negotiate PCIe 4.0 ×4. Differences between the drives and ports are confounded.

## The effect of enabling fallback on two GPUs

Both series used the same `split7` schedule. Times are seconds, including slow trials. The step column is the median of steps 2–16 within each run. Host cache is the GiB reported at close. Late counts refer to individual replica requests exceeding the deadline. The older reader had no deadline.

| Reader | Run | Step 1 | Steps 2–16 | Sampling | Through MP4 | Host cache | Late |
|---|---:|---:|---:|---:|---:|---:|---:|
| stripe | 1 | 153.23 | 24.90 | 535.87 | 558.91 | 89.64 | — |
| stripe | 2 | 50.22 | 24.84 | 429.22 | 452.11 | 89.64 | — |
| stripe | 3 | 51.98 | 24.87 | 431.44 | 456.15 | 89.64 | — |
| bounded | 1 | 55.90 | 25.78 | 447.82 | 468.14 | 88.36 | 0 |
| bounded | 2 | 53.35 | 25.63 | 443.58 | 467.01 | 88.79 | 0 |
| bounded | 3 | 66.29 | 25.68 | 469.27 | 491.22 | 89.22 | 12 |

The median through MP4 was 456.15 s with plain parallel reads and 468.14 s with fallback enabled (+2.6%). Median sampling took 431.44 and 447.82 s. The median of the per-run step medians was 24.87 and 25.68 s.

The three new runs recorded 12 late read requests in total. All 12 crossed the deadline in step 1 of run 3. The longest secondary read took 3.17 s. The secondary supplied no usable blocks in step 1 and supplied 438 in step 2. Separate trials did not experience identical drive stalls, so we cannot estimate exactly how much time fallback saved. The extra buffer copy and variation in available host cache are potential contributors to the difference in normal steps. The slowest trials were 558.91 and 491.22 s. Three earlier runs followed by three later runs cannot establish a change in worst-case latency. The two-GPU comparison uses the original three finished `split7` runs from [results.json](results.json). A separate interrupted replay did not produce an MP4 and is excluded.

## Reproduction and output checks

Windows, Ryzen 9 9950X, ASRock X870 Taichi Creator, 128 GiB, two RTX 5090 32 GB cards with **400 W power limits per GPU**. PyTorch 2.13.0+cu130, 92 GiB host / 21 GiB GPU cache settings, effective FFN chunk 8192, two CPU sampling threads and 12 direct I/O workers. The reader with fallback adds six 32 MiB scratch buffers. Available memory controls how much can stay cached. Source volume counters include other processes. No OS cache flush.

Same sailboat prompt, seed 12292026, 896×512, 5 seconds requested, 65 frames at 12.5 fps, W4A8, top-k 8, Euler 16 steps, no approximate cache. Fresh processes timed before PyTorch import through MP4 save including diagnostic writes. Environment setup, replica preparation and preflight are excluded. Use the two `--schedule split7` commands in [RUN.md](RUN.md). The local harness also watches the production queue.

All six runs were decoded with FFmpeg and rehashed from disk. Conditioning, video and audio latents, RGB, PCM and MP4 matched the one-GPU reference on this input. `python -I verify.py` checks the sample and records. Pass a local run path to check its artifacts.

## 日本語

![GPUとSSDの並列処理を組み合わせた測定結果](combined.png)

5秒指定の同じ動画を、GPU・SSD各1台では13分31秒（1回）、各2台の遅延対策ありでは7分48秒（3回の中央値）で生成しました。構成全体で42.2％短縮しました。GPUの処理分担やキャッシュ量も変わるため、SSDだけの効果はこの差から算出できません。

2枚構成で読み込み方法を比較すると、通常の並列読み込みは中央値456.15秒、遅延対策ありは468.14秒です。補助SSDの遅延は3本目の最初のステップで発生し、計12件を原本から読み直しました。最長3.17秒の遅延を観測し、次のステップでは並列読み込みに復帰しました。同一の遅延を再現した比較ではないため、対策単独で何秒節約できたかは分かりません。各回の初手・生成時間・実際のキャッシュ量は上表に記載しています。
