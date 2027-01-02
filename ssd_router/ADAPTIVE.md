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

## Route reads during generation

```powershell
python dual_ssd.py run $model $copy --upstream $up --adaptive -- --prompt "Sailboat at sunset" --seconds 5 --output clip.mp4
```

`--adaptive` uses observed read times to choose where new requests go. It defaults to 12 workers and a 240 ms replica deadline. Omit `--adaptive` for fixed stripes. Pass your usual generation flags after `--`. Run the original engine directly to use only the primary.

- With adaptive routing, a moving average gives each new sample 1/8 weight. The slower path gets fewer new requests. Above twice or three times the other path's cost, the router tries to keep only two or one outstanding on that path. Startup may wait up to 16 ms for initial feedback. A native read already in flight cannot be cancelled. Native errors propagate. The full original must remain readable. A timeout bounds the caller's wait for staged data. Process exit can still wait for a stalled OS read. A device identifier or inode change after remount can require rebuilding the mirror.
- A late replica read finishes privately. The router briefly uses the original, probes one request and ramps back up. Adaptive backoff grows from 120 ms to 2 s. Probe budgets expand up to the normal deadline. Bad or missing copies are skipped per file until exit. Other replica I/O failures pause routing for 45 s. Keep originals and replicas immutable and trusted. Verify again if in doubt, including after edits preserving timestamps. Never edit a manifest by hand.

## Reproduce the reader check

```powershell
python test_router.py -v
python bench_adaptive.py $up $model $copy block.layers.14.mlp.moe_mlp.W_down.weight
```

These tests use a 1 GiB slice of this particular W4A8 model. Adjust the name and row count for other tensors. Only the test process adds delays. Whole-tensor SHA-256 is checked outside the timer. See [results](RESULTS.md) for the distinction between I/O and end-to-end timing.
