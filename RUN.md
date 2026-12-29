# Reproducing the storage test / SSD比較手順

The portable example in [README](README.md) runs independently. The commands below are for the **Windows video benchmark**. Use a short local path, a dedicated machine and a normal user account. You need Git, Python 3.13 x64 with the Windows launcher, FFmpeg, nvidia-smi on PATH and a CUDA 13-compatible NVIDIA driver. No running ComfyUI instance is required.

Windows専用の独立したベンチマークです。GPU番号と物理ディスク番号は必ず手元で確認してください。セットアップで重みは取得しません。既存のComfyUIやGPU設定は変更しません。

## 1 · Isolate the test

```powershell
git clone https://github.com/tamayanaohito/magi2-dual-ssd-bench.git
Set-Location magi2-dual-ssd-bench
.\setup.ps1
$py = '.\.venv\Scripts\python.exe'
nvidia-smi --query-gpu=index,name,memory.free,power.limit --format=csv
Get-Partition -DriveLetter C,D | Format-Table DriveLetter,DiskNumber
```

`setup.ps1` creates a new virtual environment, installs the observed package versions, fetches [the pinned engine](https://github.com/alisson-anjos/MAGI-2-ComfyUI/commit/b4bcd825858a268a3f9359c14ba0524e35359a82) and applies two local patches. We tested the engine preparation and used an existing embedded Python environment for rendering. The fresh pip bootstrap has not been tested end to end. If a pinned wheel is unavailable, stop and check compatibility before changing versions.

## 2 · Prepare the two physical drives

```powershell
$env:MAGI_MODELS = 'C:\models\MAGI-2'
$env:MAGI_STRIPES = 'D:\MAGI-2\stripe32'
& $py -I prepare.py models
```

Use the parent of the `diffusion_models`, `text_encoders` and `vae` directories. Match [the manifest](models.json) exactly. The command above only validates. If you lack files, review model terms and disk space first. **Optional** command `& $py -I prepare.py download` obtains missing files (up to ~297 GB) and checks digests. Existing mismatches are errors. No model files go in the Git checkout. Allow extra temporary space. Set the environment variables again each time you open PowerShell.

```powershell
& $py -I prepare.py stripe
```

Use a new directory with at least 120 GiB free on a separate NVMe. Different letters alone do not guarantee separate drives. The builder verifies source shards, writes alternate 32 MiB chunks of the gate/up and down tensors, and verifies the replicas. 36 shards × 96 blocks × 32 MiB = 108 GiB. Do not edit the files or move the metadata between machines. Re-run the verification steps if anything changes, using a new destination for a rebuild. Stop on any error. Treat sidecar files and manifests as trusted local data.

既存モデルがあれば `models` で照合してください。`download` は不足分を取得する任意のコマンドです。作成先は別の物理SSDにし、120 GiB以上の空きを確保します。Bの作成は初回のみです。

## 3 · Compare one variable at a time

Keep at least 104 GiB available physical memory and commit headroom at launch, and 10 GiB free for output. Use one or two **idle RTX 5090s**. No other pending GPU jobs. Choose your own indices. `--check` performs preflight only. Run each command separately, inspect its exit status, and let temperatures settle between runs.

```powershell
# One GPU. Change only storage.
& $py -I run.py --gpu 0 --storage stripe --check
& $py -I run.py --gpu 0 --storage single
& $py -I run.py --gpu 0 --storage stripe
& $py -I run.py --gpu 0 --storage bounded

# Two GPUs. Reproduce the earlier storage comparison.
& $py -I run.py --gpu 0 1 --schedule mapped --storage single
& $py -I run.py --gpu 0 1 --schedule mapped --storage stripe

# Two GPUs, same split7 schedule. Compare parallel reads with and without fallback.
& $py -I run.py --gpu 0 1 --schedule split7 --storage stripe
& $py -I run.py --gpu 0 1 --schedule split7 --storage bounded
```

For the SSD comparison keep `--gpu` and `--schedule` fixed. Repeat in alternating order. Do not omit long steps. To stop, create a file named `STOP` in the checkout. The launcher monitors available memory and GPU temperature and terminates its own worker on guard failure. It cannot check your production job queue. The original machine used an additional site-specific queue monitor. Wait until the process exits before removing the stop file. To return to single-drive operation use `--storage single`. Nothing has to be reconstructed.

`runs/<id>` contains timings, telemetry, tensor files and the MP4. `status.json` records peak PyTorch allocations, which exclude other VRAM users. `D_exact` counts bytes served by the second drive adapter. Volume counters include unrelated reads and may be unavailable. `C` and `D` denote primary and secondary roles in the log.

```powershell
& $py -I verify.py
# Replace the example folder with a real completed run
& $py -I verify.py .\runs\YOUR-RUN-ID
```

### Handling a slow secondary drive

`bounded` uses the same replica files as `stripe`. It adds six aligned 32 MiB scratch buffers and an extra memory copy for successful replica reads. When all slots are occupied the original worker reads from A. A short read, an I/O error or a 240 ms timeout sends the affected request back to A. New requests bypass B for at least 45 s and until every late reader finishes. A late read cannot touch the model buffer. No automatic fallback is possible if A itself fails.

This is a software timeout on waiting for an optional read. It cannot cancel a stuck OS call. Shutdown still waits for outstanding workers. `D_exact` includes completed but discarded replica reads up to the sampling snapshot. `replica_used_bytes` is the subset actually delivered. Neither measures all system I/O. For diagnostics see [the stall analysis](STALLS.md).

GPU枚数・実行方式を固定し、原本のみの `single`、並列読み込みの `stripe`、遅延時に原本から読み直す `bounded` を比較します。後者2つは同じ複製ファイルを使います。異常時は作業ディレクトリに `STOP` ファイルを作ります。出力は `runs` に保存されます。動画だけが不一致ならエンコーダー差の可能性もあるため、RGBとPCMも比較してください。
