# Adaptive SSD routing · 双方向の読み込み制御

[How to run](ADAPTIVE.md) · [実行手順](ADAPTIVE.ja.md) · [Reader CSV](reader.csv) · [Linux pilot CSV](linux-pilot.csv)

## Windows · 1 GiB W4A8 read

Windows, Ryzen 9 9950X, 128 GB, Kingston KC3000 2 TB primary, HS-SSD-A4000 4 TB replica. Full mirror of 41 shards (256.09 GiB). [Reader revision](https://github.com/tamayanaohito/MAGI-2-ComfyUI/commit/cfaad049259340fe6a58c34f460fbeeb661e75c1).

Median milliseconds across three trials per condition. Dashes mark unmeasured conditions.

各条件3回の中央値です。単位はミリ秒、横棒は未測定です。

| Condition / 条件 | Native / 原本 | Fixed / 固定 | Adaptive / 動的 |
|---|---:|---:|---:|
| Normal / 通常 | 194.8 | 130.8 | 126.6 |
| Primary +30 ms / 原本に遅延 | — | 393.2 | 250.0 |
| Replica +30 ms / 複製に遅延 | — | 415.7 | 232.6 |
| Return / 遅延解除直後 | — | 136.3 | 130.4 |

The same real tensor slice was read 27 times. All SHA-256 values matched the native reference. No deadline misses or read errors occurred in these 27 reads. For each mode the router survived across the four phases. A process-local 30 ms sleep per request on one path simulated a slowdown. The actual SSDs were unchanged. The native path used direct I/O. The replica could use the OS cache. Delivered bytes include alignment padding and differ from physical traffic. We varied the mode order and kept the phase order. The hash of the full slice was outside the timer. Per-block verification was inside.

同じ実モデルの区間を27回読み、全件で原本のSHA256と一致しました。期限超過・読み込みエラーは0件。各方式で同じ制御状態を引き継いで4条件を試し、試験プロセスの指定側だけに要求ごと30msの待ち時間を入れました。原本は直接読み込み、複製はOSキャッシュも使います。全体のハッシュ照合は時間外、複製の区間ごとの照合は時間内です。表は動画生成時間や物理転送量を示すものではありません。

## Linux · Gen5 + Gen4

An earlier router revision was tested against existing identical 512 MiB ranges of expert data on Ubuntu. Each paired trial had a Gen5-only reference before and after it. We adapted offsets for an existing partial copy and checked every result. Device counters showed reads on both drives. The 12 paired trials used **different ranges** to reduce cache reuse. The Gen5-only timings varied widely. These are exploratory I/O observations, with no model inference.

| Primary / 原本 | Fixed / 固定 | Adaptive / 自動 |
|---|---:|---:|
| BIWIN X570 PRO Gen5 ×4, ext4 | 600 ms | 188 ms |
| Kingston KC3000 Gen4 ×4, NTFS via FUSE | 752 ms | 463 ms |

Ubuntuで既存の部分複製を利用した開発途中の計測です。各3回、実読量とSHA256を確認しました。キャッシュの再利用を抑えるため試行ごとに異なる512MiB区間を使用し、各試行の前後で同じ区間をGen5だけでも測りました。単独の時間も大きく変動しています。SSDの世代に加えてファイルシステムと接続経路が異なり、モデル推論速度は測っていません。

## End-to-end check · 動画生成の確認

One early adaptive build completed an offline W4A8 render on one RTX 5090 at 400 W with the proposed upstream reader, 896×512, 5 s requested, 16 steps, seed 12292026, RAM/VRAM cache 80/14 GiB. CLI wall time was 1,055.09 s. All 65 frames and stereo audio decoded. The replica supplied 927,460,888,576 bytes with two late requests and no reported errors. This run preceded the current concurrency limits. There is no matched end-to-end comparison or visual equivalence claim.

上流の計測機能と初期の自動配分版でRTX 5090を1枚、400Wで使用。5秒指定の動画が1,055.09秒で完成し、65フレームとステレオ音声の全デコードを確認しました。複製側の期限超過は2件、エラーは0件。現在の同時読み込み制限を加える前の完走試験で、動画全体の高速化や同等画質は未判定です。
