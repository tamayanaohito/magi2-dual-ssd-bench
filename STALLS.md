# When one SSD stalls during a MAGI-2 render

[日本語](#日本語) · [Reproduction](RUN.md) · [Per-step measurements](single-gpu.json) · [Two-GPU experiments](DUAL-GPU.md)

On one RTX 5090, parallel reads improved the typical denoising step. Three very slow steps more than erased that gain. With a timeout and a complete copy of the weights on A, the renderer could keep working while B was unresponsive.

| Storage mode | Sampling | Median step 2–16 | Through MP4 |
|---|---:|---:|---:|
| `single` · A only | 789.26 s | 47.95 s | 810.64 s |
| `stripe` · A + B | 957.05 s | 38.83 s | 980.30 s |
| `bounded` · A + B with fallback | 654.45 s | 38.11 s | 674.65 s |

![Denoising times by step for all three runs](stages.svg)

**One completed run per mode.** Elapsed time fell by 16.8% against A alone and 31.2% against plain striping in this sample. The original baseline was recorded earlier. No randomized order or cold-cache guarantee. The frequency and duration of stalls can vary. These trials do not isolate the exact savings attributable to the timeout.

## What changed

* In `stripe`, steps 1, 5 and 9 took about 149, 152 and 147 s. Relative to A alone they cost 286 s extra. The other 13 steps saved about 118 s overall during sampling.
* In `bounded`, each optional 32 MiB read gets a private aligned buffer. After 240 ms of waiting, the requesting worker fetches the same bytes from A. It bypasses B for at least 45 s and until delayed work drains. Only the caller copies successful data into the model. This costs about 192 MiB of extra buffers and a copy per successful read. See [implementation](bounded.py) and [fault tests](test_bounded.py).
* The new run logged 12 late reads, 0 read errors and 0 pending reads at the sampling snapshot. B supplied 1074.4 GB of usable blocks. After timeouts in steps 2 and 3, reads from B resumed in step 4. A permanently stuck OS call can still hold up shutdown.

## Where the delay appeared

The [KC3000](https://www.kingston.com/en/ssd/kc3000-nvme-m2-solid-state-drive) on A has DRAM and connects to the CPU. The [A4000](https://www.hiksemitech.com/cn/homepage/products/consumerssd/a4000.html) on B is DRAM-less and connects through the [motherboard chipset](https://www.asrock.com/mb/AMD/X870%20Taichi%20Creator/index.us.asp#Specification). Both negotiated PCIe 4.0 ×4.

[Windows physical-disk counters](disk-window.csv) captured part of the bounded run, beginning during step 2. In three consecutive samples B had a queue depth of seven with no read throughput. A continued reading. As B recovered, its average read latency reached 3.159 s in one sample. These system-wide counters include other activity. Zero latency when no reads completed is uninformative. Neither drive nor slot was swapped. Controller behavior, competing traffic and thermals remain possible factors. Drive temperatures were unavailable.

## Reproduction

Use [the one-GPU commands](RUN.md) with identical settings in fresh processes. This Windows PC had a Ryzen 9 9950X, 128 GiB RAM and two 32 GB RTX 5090s capped at 400 W **each**. Only one GPU ran this experiment. The benchmark used the same 896×512 sailboat scene, 65 frames, seed 12292026, Euler 16 steps, W4A8, top-k 8, exact mode, 80 GiB RAM and 14 GiB VRAM cache settings. Timings include model startup inside the worker, diagnostics and MP4 output. Preflight and creating the replica are excluded. All three outputs matched the [reference](sample.mp4) by SHA-256 for conditioning, video and audio latents, RGB, PCM and MP4. One prompt and seed cannot establish equivalence across inputs.

The earlier two-GPU measurements use separate schedules. An additional two-GPU replay was interrupted and is excluded from completed timings. There is no two-GPU measurement of `bounded` here.

## 日本語

RTX 5090を1枚使い、同じ動画を各条件1回生成しました。原本のみで810.64秒、単純な並列読み込みで980.30秒、遅延時に原本へ切り替える方式で674.65秒でした。出力は映像・音声・MP4を含む6項目で一致しました。

Dの読み込みを240ミリ秒待っても終わらない場合、その部分をCから読み直します。45秒以上待ち、遅れていた処理が終了したら並列に戻します。今回はDの応答遅延を実測しました。SSDの機種と接続先が両方異なるため、チップセット経由とDRAMの有無の影響は切り分けられていません。
