# Which SSD should handle the next read?

[日本語](ADAPTIVE.ja.md) · [Base setup](README.md) · [Measurements](RESULTS.md)

A full local mirror lets either disk serve the same weight range. The router follows the observed time to deliver verified bytes. The primary stays intact and remains the final fallback. You can start with one GPU.

## Setup

Use the Python environment for MAGI-2 and a trusted upstream checkout with the `on_primary_read` callback. The tested fork is [cfaad04](https://github.com/tamayanaohito/MAGI-2-ComfyUI/tree/cfaad049259340fe6a58c34f460fbeeb661e75c1). Run these commands in `ssd_router`. Pick different physical drives, an existing parent folder and a new destination. The full mirror takes roughly the model's size again (256.09 GiB for the tested set). Use the [alternating layout](README.md) to save space if you only need to reroute copied stripes.

```powershell
$up = 'C:\Tools\MAGI-2-ComfyUI'
$model = 'C:\models\w4a8_sharded'
$copy = 'D:\models\magi-mirror'
python dual_ssd.py plan $model $copy --mirror
python dual_ssd.py prepare $model $copy --mirror
python dual_ssd.py verify $model $copy
```

## Calibrate once while idle

Use the desktop app **or** the CLI. For the app, use standard desktop Python with Tk, select your engine's Python executable, trusted checkout, original shards, mirror folder and a new JSON path. Click **Measure and save**. The app runs the selected local Python and backend. Only use trusted files. The CLI also accepts a single original file.

```powershell
python calibration_app.py
# CLI
python calibrate.py $model $copy $up ssd.json
python dual_ssd.py run $model $copy --upstream $up --profile ssd.json -- --prompt "Sailboat at sunset" --seconds 5 --output clip.mp4
```

Keep your usual encoder, decoder and cache flags after `--`. Loading a profile never edits global settings. Omit `--profile ssd.json` and add `--adaptive` for uncalibrated feedback. Without either option the router uses fixed stripes. To disable the adapter, use the original engine CLI. No ComfyUI GUI setting is changed.

- Calibration samples fifteen distinct 128 MiB regions at random (1.875 GiB) and checks them against the manifest. It can replace cached mixed trials, up to 24 total reads (3 GiB). It needs a full mirror with that many complete blocks. It times the original and copy independently through the same native direct I/O pool with up to 12 concurrent reads, including copy verification on the replica, then tries 1, 4 and 12 replica workers using the same initial costs. Each option gets three trials. Different regions and OS cache state can affect comparisons.
- A candidate needs a median at least 3% faster than native, two wins out of three, verified replica hits and no timeouts. The app checks local read counters on Windows drive letters and Linux block devices. It excludes trials with less than 80% of the expected bytes on either active device or unavailable counters. Inconclusive standalone measurements select native reads. Background I/O can inflate counters. Avoid concurrent work and two partitions on one disk. No system cache flush is performed.
- The JSON records trial times, device counters, the chosen limit, initial per-MiB costs and a deadline based on four times the 95th percentile for a 4 MiB replica request (32–240 ms). Zero workers selects native reads. An inconclusive result saves a conservative fallback. A positive worker limit is nominal. If the primary becomes at least twice as expensive, up to 12 workers may serve the replica. A profile is tied to the local manifest, platform and destination volume. Recalibrate after changing the hardware or layout. If the replica was just created and is cached, retest later with a new output name.
- With adaptive routing, a moving average gives each new sample 1/8 weight. The slower path gets fewer new requests. Above twice or three times the other path's cost, the router tries to keep only two or one outstanding on that path. Startup may wait up to 16 ms for initial feedback. A native read already in flight cannot be cancelled. Native errors propagate. The full original must remain readable. A timeout bounds the caller's wait for staged data. Process exit can still wait for a stalled OS read. A device identifier or inode change after remount can require rebuilding the mirror.
- A late replica read finishes privately. The router briefly uses the original, probes one request and ramps back up. Adaptive backoff grows from 120 ms to 2 s. Probe budgets expand up to the normal deadline. Bad or missing copies are skipped per file until exit. Other replica I/O failures pause routing for 45 s. Keep originals and replicas immutable and trusted. Verify again if in doubt, including after edits preserving timestamps. Never edit a manifest by hand.

## Reproduce the reader check

```powershell
python test_router.py -v
python test_calibrate.py -v
python bench_adaptive.py $up $model $copy block.layers.14.mlp.moe_mlp.W_down.weight --profile ssd.json
```

These tests use a 1 GiB slice of this particular W4A8 model. Adjust the name and row count for other tensors. Only the test process adds delays. Whole-tensor SHA-256 is checked outside the timer. See [results](RESULTS.md) for the distinction between I/O and end-to-end timing.
