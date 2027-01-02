# Adaptive SSD routing · 双方向の読み込み制御

[How to run](ADAPTIVE.md) · [実行手順](ADAPTIVE.ja.md) · [Reader CSV](reader.csv) · [Calibration CSV](calibration.csv) · [Linux pilot CSV](linux-pilot.csv)

## Windows · 1 GiB W4A8 read

Windows, Ryzen 9 9950X, 128 GB, Kingston KC3000 2 TB primary, HS-SSD-A4000 4 TB replica. Full mirror of 41 shards (256.09 GiB). [Reader revision](https://github.com/tamayanaohito/MAGI-2-ComfyUI/commit/cfaad049259340fe6a58c34f460fbeeb661e75c1).

Median milliseconds, three trials. The rightmost column shows the calibrated replica's share of delivered bytes. Dashes mark unmeasured conditions.

各3回の中央値、単位はミリ秒。右端は測定設定を使ったときに複製ファイルから渡した割合です。空欄は未測定です。

| Condition / 条件 | Native / 原本 | Fixed / 固定 | Adaptive / 自動 | Calibrated / 測定設定 | Replica / 複製 |
|---|---:|---:|---:|---:|---:|
| Normal / 通常 | 194.8 | 130.8 | 126.6 | 128.3 | 44.9% |
| Primary +30 ms / 原本に遅延 | — | 393.2 | 250.0 | 248.9 | 89.8% |
| Replica +30 ms / 複製に遅延 | — | 415.7 | 232.6 | 265.1 | 9.8% |
| Return / 遅延解除直後 | — | 136.3 | 130.4 | 144.7 | 43.8% |

The same real tensor slice was read 39 times. All SHA-256 values matched the native reference. No deadline misses or read errors occurred in these 39 reads. For each mode the router survived across the four phases. A process-local 30 ms sleep per request on one path simulated a slowdown. The actual SSDs were unchanged. The native path used direct I/O. The replica could use the OS cache. Delivered bytes include alignment padding and differ from physical traffic. We varied the mode order and kept the phase order. The hash of the full slice was outside the timer. Per-block verification was inside.

The desktop app chose 12 workers and a 201 ms deadline. In calibration, native 128 MiB reads took 30.4 ms at the median and the chosen combination took 19.2 ms. One mixed sample lacked enough physical reads and was replaced. Earlier runs picked different limits. The profile was faster than fixed under both injected delays, but slightly slower immediately after the delay ended. Uncalibrated feedback also worked well. No general advantage for a saved profile is established.

同じ実モデルの区間を39回読み、全件で原本のSHA256と一致しました。期限超過・読み込みエラーは0件。各方式で同じ制御状態を引き継いで4条件を試し、試験プロセスの指定側だけに要求ごと30msの待ち時間を入れました。原本は直接読み込み、複製はOSキャッシュも使います。全体のハッシュ照合は時間外、複製の区間ごとの照合は時間内です。表は動画生成時間や物理転送量を示すものではありません。

今回の画面版は上限12件・201msを選びました。128MiBの測定中央値は原本30.4ms、採用候補19.2ms。実読量不足の1件を別の区間で再測定しました。以前の試行では別の設定も選ばれました。遅延中は固定配分より速く、解除直後は遅くなりました。事前測定なしの自動配分も良好で、測定設定が常に最速とは言えません。

## Linux · Gen5 + Gen4

An earlier router revision was tested against existing identical 512 MiB ranges of expert data on Ubuntu. Each paired trial had a Gen5-only reference before and after it. We adapted offsets for an existing partial copy and checked every result. Device counters showed reads on both drives. The 12 paired trials used **different ranges** to reduce cache reuse. The Gen5-only timings varied widely. These are exploratory I/O observations, with no model inference.

| Primary / 原本 | Fixed / 固定 | Adaptive / 自動 |
|---|---:|---:|
| BIWIN X570 PRO Gen5 ×4, ext4 | 600 ms | 188 ms |
| Kingston KC3000 Gen4 ×4, NTFS via FUSE | 752 ms | 463 ms |

Ubuntuで既存の部分複製を利用した開発途中の計測です。各3回、実読量とSHA256を確認しました。キャッシュの再利用を抑えるため試行ごとに異なる512MiB区間を使用し、各試行の前後で同じ区間をGen5だけでも測りました。単独の時間も大きく変動しています。SSDの世代に加えてファイルシステムと接続経路が異なり、モデル推論速度は測っていません。

In a separate 2 GiB synthetic test the Gen4 device counters showed cached data. Calibration selected native fallback in both directions. 合成データ2GiBの別試験ではGen4の物理読出量を確認できず、両方向とも原本のみの暫定設定を保存しました。

## End-to-end check · 動画生成の確認

One early adaptive build completed an offline W4A8 render on one RTX 5090 at 400 W with the proposed upstream reader, 896×512, 5 s requested, 16 steps, seed 12292026, RAM/VRAM cache 80/14 GiB. CLI wall time was 1,055.09 s. All 65 frames and stereo audio decoded. The replica supplied 927,460,888,576 bytes with two late requests and no reported errors. This run preceded the concurrency limits and calibration changes. There is no matched end-to-end comparison or visual equivalence claim.

上流の計測機能と初期の自動配分版でRTX 5090を1枚、400Wで使用。5秒指定の動画が1,055.09秒で完成し、65フレームとステレオ音声の全デコードを確認しました。複製側の期限超過は2件、エラーは0件。最終版の同時数制御と測定機能を加える前の完走試験で、動画全体の高速化や同等画質は未判定です。
