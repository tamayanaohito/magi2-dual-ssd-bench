# Read MAGI-2 weights from two SSDs

**English** · [日本語](README.ja.md) · [Project and earlier measurements](../README.md)

[Adaptive routing and measurements](ADAPTIVE.md) explains how to move new requests toward either drive as read times change.

This optional CLI adapter uses [MAGI-2-ComfyUI PR #5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/5). Keep the complete model on SSD 1. Put a verified copy of alternating 32 MiB blocks on SSD 2. While MAGI-2 reads multiple chunks at once, both drives can supply data. If SSD 2 stalls, the original file can still supply those bytes.

It works independently of GPU scheduling. A single GPU is enough to try the adapter if your normal MAGI-2 install already runs. It has no GPU-specific kernels. Hardware compatibility still depends on the upstream engine.

**Who benefits?** Try this when the same weights stream from disk throughout denoising and SSD 1 is busy while the GPU waits. A memory-resident model, shared PCIe bandwidth, a slow secondary SSD or CPU hashing overhead can leave you with no gain or even slow you down. Two partitions on one SSD do not add bandwidth.

## Try it without model weights

Use the Python environment that already runs the upstream CLI. The router needs Python 3.10+ and no extra packages. The direct I/O check needs the upstream reader and its dependencies including PyTorch. Run from this folder. Examples use Windows PowerShell. Change paths for your machine.

```powershell
$up = 'C:\Tools\MAGI-2-ComfyUI'
python test_router.py -v
python check_direct.py $up C:\Temp D:\Temp
```

Use two existing writable scratch folders. The check creates temporary files (~100 MiB primary and ~64 MiB secondary), reads a synthetic tensor through the real single-file and sharded APIs, then simulates a missing replica. It requires active direct I/O on the primary. The three checks must report matching SHA-256 values. It does not generate a video.

### What was tested

An earlier revision passed 12 CPU tests. On Windows, using two scratch directories on the same NTFS volume, both modes passed the single-file, indexed and missing-replica checks with the actual reader. To run the second set, use `python check_direct.py $up C:\Temp D:\Temp --readinto`. This validates the bytes, even where there is no second physical drive.

On Windows with upstream `ec71ad3`, eight CPU tests passed and the CLI loaded its help screen. The separate real reader check used two Gen4 SSDs. Replica reads served 52 MiB for a single file and 48 MiB through the shard index in one run. The original path supplied the rest. Both tensor hashes matched, including a third read after removing the replica. The hit count depends on scheduling. This checks data integrity, not video generation speed. [Later end-to-end results with alternating stripes](https://github.com/alisson-anjos/MAGI-2-ComfyUI/issues/7).

## Prepare a model once

Use a trusted [checkout with the callback](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/ec71ad3e4108fbf39faa33277efe87ebaa9a7b0f). This is separate from the older pinned benchmark in the repository root. Use two physical SSDs. Choose one UNet file or a folder containing only its shards, and a **new** replica directory with an existing parent. Plan first.

```powershell
$model = 'C:\models\diffusion_models\w4a8_sharded'
$copy = 'D:\models\magi-replicas'
python dual_ssd.py plan $model $copy
python dual_ssd.py prepare $model $copy
python dual_ssd.py verify $model $copy
```

- Plan checks space without writing. For our 41-shard W4A8 set the estimate was 127.625 GiB. Your size can differ.
- Prepare reads selected blocks, writes only new files and verifies the copies before writing the manifest. Verify compares every copied byte against the original. Incomplete builds are never used. If interrupted, use a new target name or remove only the incomplete replica folder after checking its contents.
- Keep both inputs and the local manifest immutable. Never use someone else's manifest. After replacing, moving or modifying the model, build a fresh set. Source changes detected at startup are rejected. Each replica read checks its covered 1 MiB units against SHA-256 values recorded at preparation. These checks protect against accidental corruption and do not authenticate a malicious manifest.

## Generate

First run the normal upstream `cli_test.py` successfully. Replace `cli_test.py --unet MODEL` with the launcher below and keep your usual flags after the standalone `--`. Include your encoder, decoder, memory and other options if your installation requires them. Use a fresh output path.

```powershell
python dual_ssd.py run $model $copy --upstream $up -- --prompt "A small sailboat crossing a bay" --seed 42 --seconds 5 --output routed.mp4
```

This binds the callback to the upstream W4A8 reader only for this CLI process. No ComfyUI files are edited. Launching the GUI separately will not enable it. To disable, return to the ordinary upstream command. After all readers exit you can remove the dedicated replica folder. Keep the originals.

**Read the counters.** `hits` and `replica_bytes` count verified data actually supplied by SSD 2's file. Zero hits means no routing benefit. Buffered operations, out-of-range requests and padded tails use the primary. Alternating copies also exclude requests crossing stripe boundaries. The replica uses ordinary file reads, so OS caching can affect physical I/O. Measure actual disk traffic separately.

- Defaults are six replica workers and a 240 ms wait per eligible request. Set e.g. `--deadline-ms 145 --workers 4` before the separator to tune. When all workers are busy, requests immediately use the primary.
- In fixed mode, after a timeout the adapter stops routing until late reads finish and a 1.5 s cooldown passes. One probe then gets up to 90 ms. Repeated probe timeouts double the cooldown up to 12 s. After three failed probes the full deadline is available. Missing or corrupt copies are skipped per file for this process. Other I/O failures trigger 45 s of fallback. The worker only owns private bytes and cannot overwrite the original reader's buffer after a timeout. Shutdown waits for running OS reads, so the timeout does not guarantee a bounded exit time.
- Compare with and without the adapter using the same engine, seed, input, batch, caching, resolution, scheduler and output settings. Alternate order and compare medians through completed MP4, plus decoded frames and audio. A different MP4 hash can also reflect container metadata.
- [Earlier timing data](../STALLS.md) came from a separate custom adapter and GPU pipeline. Those numbers are **not measurements of this new launcher**. No speedup is guaranteed.

## Optional synchronous reads

After preparing the replica, try the same command with a fresh output name.

```powershell
python dual_ssd.py run $model $copy --upstream $up --readinto -- --prompt "A small sailboat crossing a bay" --seed 42 --seconds 5 --output sync.mp4
```

For ranges aligned to whole 1 MiB verification blocks, the calling thread reads into the final host buffer, checks each hash and counts accepted bytes in `readinto_bytes`. Partial units and recovery probes keep using private buffers. A synchronous read can outlast the deadline. The router waits for it to finish before returning control. On failure or timeout the destination may be dirty. The upstream reader must overwrite the entire range from the primary on `None`. Keep the staged default if prompt fallback matters more than avoiding a copy. Neither path bypasses the replica filesystem cache.

When [#11](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/11) is present, the launcher supplies the callback to one CLI call. On a reader-only [#5](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/5) checkout the compatibility path temporarily replaces the reader symbol and arguments. Use a dedicated process. [#12](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/12) concerns a separate buffered path and is optional.

## Python API

```python
# Import PreadSafetensors from your installed upstream backend.
from dual_ssd import Router
with Router(model_path, replica_dir) as route:
    with PreadSafetensors(model_path, direct_io=True, direct_read=route) as reader:
        tensor = reader.read_tensor_direct(tensor_name)
    print(dict(route.stats))
```

Use concurrent upstream reads. Callers must finish and close readers before leaving the router context. No weights are included. See [license](../LICENSE) and [notice](../NOTICE).
