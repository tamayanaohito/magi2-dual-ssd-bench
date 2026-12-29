# MAGI-2のベンチマークを再現する

[English](RUN.md) · **日本語**　|　[概要](README.ja.md) · [統合結果](COMBINED.ja.md) · [GPUの分担](DUAL-GPU.ja.md) · [SSDの遅延対策](STALLS.ja.md) · 導入手順

SSDの読み込みだけを確認する場合は、[GPUやモデルが不要なPythonの例](README.ja.md)を使えます。以下は動画を生成して時間と出力を測るWindows専用の手順です。

## 1. 環境を準備する

ほかの作業がないPCで、一般ユーザーとしてPowerShellを起動し、短いパスの作業用フォルダに移動します。Git、Windowsランチャー付きのPython 3.13 x64、FFmpeg、CUDA 13に対応するNVIDIAドライバーを用意してください。`nvidia-smi` と `ffmpeg` をPowerShellから呼び出せる必要があります。ComfyUIを起動する必要はありません。

```powershell
git clone https://github.com/tamayanaohito/magi2-dual-ssd-bench.git
Set-Location magi2-dual-ssd-bench
.\setup.ps1
$py = '.\.venv\Scripts\python.exe'
nvidia-smi --query-gpu=index,name,memory.free,power.limit --format=csv
Get-Partition -DriveLetter C,D | Format-Table DriveLetter,DiskNumber
```

`setup.ps1` は仮想環境を作成し、測定時のパッケージを指定バージョンでインストールします。[固定したエンジン](https://github.com/alisson-anjos/MAGI-2-ComfyUI/commit/b4bcd825858a268a3f9359c14ba0524e35359a82)を取得してパッチを2つ適用します。この段階では重みを取得せず、既存のComfyUIやGPU設定も変更しません。

エンジンの準備は確認済みです。実際の生成には既存の組み込みPython環境を使用したため、まっさらな環境でのpipインストールから動画生成までの一連の手順は未検証です。指定版のパッケージを入手できない場合は互換性を確認してからバージョンを変更してください。

## 2. モデルと補助SSDを準備する

次のドライブ文字は例です。上のコマンドでGPUの番号と物理ディスク番号を確認し、パスを手元の環境に合わせてください。別のドライブ文字でも、同じ物理ディスクを指すことがあります。

```powershell
$env:MAGI_MODELS = 'C:\models\MAGI-2'
$env:MAGI_STRIPES = 'D:\MAGI-2\stripe32'
& $py -I prepare.py models
```

`MAGI_MODELS` は `diffusion_models`、`text_encoders`、`vae` が入っている親フォルダです。`models` は[一覧](models.json)との照合だけを行います。ファイルが不足しているときは、利用条件と空き容量を確認してから、必要に応じて `& $py -I prepare.py download` を使います。不足分だけを最大約297 GB取得し、ハッシュ値を照合します。既存ファイルの不一致はエラーになります。一時領域の余裕も確保し、重みはGitの作業フォルダの外に置きます。PowerShellを開き直したら `$py` と環境変数を再設定してください。

```powershell
& $py -I prepare.py stripe
```

原本と異なる物理NVMe SSDに、120 GiB以上空きのある新しい保存先を指定します。元ファイルを照合後、gate/upとdownのテンソルを32 MiBずつ一つおきに複製し、複製先も照合します。36ファイル × 96ブロック × 32 MiBで追加容量は108 GiBです。

複製ファイルや管理情報を手作業で変更せず、別のPCに管理情報を移さないでください。信頼できるローカルのファイルだけを使用します。変更があれば検証し直し、再構築には新しい保存先を使います。エラーが出たらそこで停止してください。

## 3. 比較条件をそろえて実行する

起動時に空き物理メモリとコミット可能な残量が**それぞれ104 GiB以上**、出力先に10 GiB以上必要です。ほかのGPUジョブやキューがないことを確認し、空いているRTX 5090を1枚または2枚選びます。`--check` は事前検査だけを行います。各コマンドは個別に実行し、終了状態を確認して温度が落ち着いてから次を実行します。

```powershell
# GPUを1枚使い、読み込み方法だけを変更
& $py -I run.py --gpu 0 --storage stripe --check
& $py -I run.py --gpu 0 --storage single
& $py -I run.py --gpu 0 --storage stripe
& $py -I run.py --gpu 0 --storage bounded

# GPUを2枚使い、初期のSSD比較を再現
& $py -I run.py --gpu 0 1 --schedule mapped --storage single
& $py -I run.py --gpu 0 1 --schedule mapped --storage stripe

# GPUを2枚使い、split7で遅延対策の有無を比較
& $py -I run.py --gpu 0 1 --schedule split7 --storage stripe
& $py -I run.py --gpu 0 1 --schedule split7 --storage bounded
```

SSDを比較するときは `--gpu` と `--schedule` を固定します。順序の影響を抑えるには交互に反復し、時間がかかった回も記録します。`single` は原本のみ、`stripe` は通常の並列読み込み、`bounded` は遅延時に原本から読み直す方式です。原本は常に残るので、`single` に戻す際の再構築は不要です。

**停止するには**リポジトリの直下に `STOP` というファイルを作ります。起動プログラムは空きメモリとGPU温度を監視し、異常時は自分のワーカーを終了します。外部の制作キューは監視しません。測定機では別の監視処理を併用しました。プロセス終了を確認してから `STOP` を取り除いてください。

## 4. 動画と記録を照合する

```powershell
& $py -I verify.py
# YOUR-RUN-ID は完走した実際のフォルダ名に置き換える
& $py -I verify.py .\runs\YOUR-RUN-ID
```

引数なしでは公開サンプルと測定記録を照合します。完走したフォルダを指定すると、保存されたテンソルとMP4のハッシュ値を再計算します。MP4だけが異なる場合はエンコーダー差の可能性があるため、RGBとPCMも比較してください。

`runs/<id>` に所要時間、監視ログ、テンソル、MP4が保存されます。`status.json` のピーク値はPyTorchの割り当て量で、他のVRAM利用は含みません。ログの `C` は原本、`D` は補助SSDを表します。Windowsのボリューム統計にはほかの処理も含まれ、取得できない場合もあります。

## 補助SSDが遅れたときの動作

`bounded` は `stripe` と同じ複製を使います。32 MiBの一時バッファを6個確保し、読み込みに成功したデータをメモリ内で1回コピーします。全バッファの使用中は原本を読みます。読み込み不足、入出力エラー、240ミリ秒の時間超過が発生した場合も、原本から該当部分を読み直します。最低45秒が経過し、遅れていた処理がすべて完了するまで、補助SSDへの新規要求を控えます。

遅れて完了した読み込みはモデル用メモリを上書きできません。原本側の障害には対応できません。また、OS側の処理を取り消す機能はないため、終了時には未完了の処理を待ちます。

`D_exact` はサンプリング終了時までに補助SSDから読み終えた量で、破棄した分も含みます。`replica_used_bytes` は実際に使った分です。どちらもシステム全体の読み込み量とは異なります。[遅延の実測と対策](STALLS.ja.md)も参照してください。
