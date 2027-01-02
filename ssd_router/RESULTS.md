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

<a id="dual-gpu"></a>
## Two RTX 5090s · 2枚で1本を生成

[Six runs · 全測定値](render.csv) · [Prompt · 指示文](../benchmarks/windows.json) · [Router code · 測定版](https://github.com/tamayanaohito/magi2-dual-ssd-bench/tree/60cfd2e0656282583650795041eb0853b61cead1/ssd_router)

| Median · 中央値 | A · Existing / 現行 | B · Calibrated / 自動設定 |
|---|---:|---:|
| Startup to sampling · 初期処理 (s) | 20.01 | 15.76 |
| Sampling · サンプリング (s) | 362.60 | 421.30 |
| Decode and export · 後処理 (s) | 7.77 | 7.84 |
| Full render · MP4保存まで (s) | 390.28 | 447.26 |
| Accepted replica payload · 複製側から採用 (GiB) | 632.69 | 191.91 |

Windows, 9950X, 128 GB RAM, two 400 W RTX 5090s, KC3000 2 TB and HS-SSD-A4000 4 TB. Custom W4A8 renderer, Mamad Attention, 7+9 head split, Euler, 16 steps, top-k 8, 896×512, 12.5 fps, 5 s requested, seed 12292026. Fresh process per clip in order A1 B1 B2 A2 A3 B3. The timer starts before model imports and stops after MP4 export. Mirror creation, calibration, idle checks and output validation are outside it. Each row has its own median. No OS cache flush. The first A run followed a 256.09 GiB mirror build and calibration. The second pair reversed the order.

- **A** uses a partial replica, direct reads with a 100 ms deadline and smaller recovery probes. **B** uses the public router in a local adapter with a full mirror, private staging and SHA-256 checks per MiB. Both use 32 MiB jobs across two six-thread queues. This compares complete reader configurations. It cannot separate the cost of copying, hashing, placement or scheduling.
- Calibration on 128 MiB regions with 4 MiB requests selected 12 replica workers and 57 ms. Median read time was 29.49 ms on the original alone and 22.32 ms with 12 workers. With the renderer's larger requests B logged 1,987 / 2,038 / 1,752 timeouts per clip. A and B count deadlines differently. Both fell back to the original and recorded zero read errors.
- All six outputs matched the same reference for conditioning, latents, RGB, PCM and MP4. Every export decoded successfully. This checks one prompt and seed. Three pairs on a single system do not predict results on other drives.

同じ入力・シードで毎回新しいプロセスを起動し、現行→自動、自動→現行、現行→自動の順に生成しました。W4A8、Mamad Attention、7＋9分割、Euler 16ステップ、top-k 8、896×512、12.5fps、5秒指定、シード12292026です。計測はモデル関連の読み込み前からMP4保存まで。複製作成、キャリブレーション、空き確認、出力検査は除外し、各行ごとに中央値を求めました。OSのキャッシュは消去していません。最初の現行版は256.09GiBの複製作成と自動測定の直後でした。

- 現行版は重みの一部を複製し、直接読み込み、100msの期限と小さい読み込みでの復帰確認を使います。自動設定版は全量を複製し、一時バッファで1MiBごとにSHA-256を確認してから転送します。両方とも生成時は32MiB単位、6スレッドずつの2キューです。複製範囲や検算、転送方法も変わるため、振り分けだけの効果は分離できません。
- 4MiB単位で128MiBを読む自動測定の中央値は原本単独29.49ms、12ワーカーで22.32msでした。選ばれた57msの期限を動画生成に使うと、自動設定版で各回1,987 / 2,038 / 1,752件の期限超過を記録しました。両方式の期限の数え方は異なります。いずれも原本から読み直せて、読み込みエラーは0件でした。
- 6本すべてで入力テンソル、映像・音声の潜在表現、RGB、PCM、MP4が基準に一致し、全編をデコードできました。1台のPC、1種類の指示とシード、各3回での結果です。

### Request size check · 読み込み単位の追加検証

We kept the 57 ms profile and used the upstream reader with one 12-thread pool and no GPU. Each run read a different 1 GiB region, verified its SHA-256 blocks and checked device counters. Order in MiB was 4, 32, 32, 4, 4, 32.

| Request · 単位 | 1 GiB median · 中央値 | Timeouts per run · 各回の期限超過 | Median accepted replica data · 複製側採用量の中央値 |
|---|---:|---:|---:|
| 4 MiB | 141.57 ms | 0 / 0 / 0 | 432 MiB |
| 32 MiB | 140.46 ms | 4 / 3 / 6 | 160 MiB |

The larger requests missed deadlines more often, while the median time to read 1 GiB was similar. Timing a short read cannot establish how much of the render slowdown came from the deadline. Calibrate with the request size and queues used by the renderer, then time a complete clip.

GPUを使わず、上流リーダーの12スレッドの単一キューで同じ57ms設定を使いました。4、32、32、4、4、32MiBの順に毎回異なる1GiB領域を読み、ブロックのSHA-256と実ドライブの読み取り量を確認しました。32MiBで期限超過が増えても、1GiBの所要時間はほぼ同じです。動画の遅れの何秒分が期限設定によるものかは未確定です。実際の読み込み単位とキュー構成に合わせた測定に加え、動画の保存まで確認することを勧めます。
