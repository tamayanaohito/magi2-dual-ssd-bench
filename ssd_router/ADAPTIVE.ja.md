# 2台のSSDの速さに合わせて読み込み先を選ぶ

[English](ADAPTIVE.md) · [基本設定](README.ja.md) · [測定結果](RESULTS.md)

重みを丸ごと複製し、同じ区間をどちらのSSDからも読めるようにします。原本が遅くなると複製から、複製が遅くなると原本から多めに読みます。GPUが1枚でも使えます。

## 準備

MAGI-2用のPythonと、`on_primary_read` に対応した上流コードを使います。検証したフォークは [cfaad04](https://github.com/tamayanaohito/MAGI-2-ComfyUI/tree/cfaad049259340fe6a58c34f460fbeeb661e75c1) です。`ssd_router` フォルダーで実行してください。物理的に別のSSD上に、親フォルダーが存在する新しい保存先を指定します。完全複製には重みとほぼ同じ空き容量が必要です。今回の41分割版は256.09GiBです。[省容量の交互複製](README.ja.md)では複製した区間だけ振り分けられます。

```powershell
$up = 'C:\Tools\MAGI-2-ComfyUI'
$model = 'C:\models\w4a8_sharded'
$copy = 'D:\models\magi-mirror'
python dual_ssd.py plan $model $copy --mirror
python dual_ssd.py prepare $model $copy --mirror
python dual_ssd.py verify $model $copy
```

## 生成中に振り分ける

```powershell
python dual_ssd.py run $model $copy --upstream $up --adaptive -- --prompt "Sailboat at sunset" --seconds 5 --output clip.mp4
```

`--adaptive` は実行中の読み込み時間を使い、次の要求を振り分けます。既定は最大12ワーカー、複製側の待ち時間は240msです。固定配分を使う場合は `--adaptive` を省略してください。`--` の後には普段の生成オプションを指定できます。元のエンジンを直接起動すれば、原本だけで実行できます。

- 自動配分では新しい計測値を1/8ずつ反映します。片方の所要時間が他方の2倍以上なら同時に2件、3倍以上なら1件を目安に振り分けます。開始直後は初回結果を最大16ms待ちます。発行済みの原本読み込みは中断できません。原本のエラーは呼び出し元に伝わります。終了時にはOSで止まった読み込みの完了を待つ場合があります。再マウントでデバイス番号やinodeが変わると、複製の再作成が必要になることがあります。
- 複製が期限を超えたら原本に戻し、120msから最長2秒まで間隔を延ばしながら1件ずつ復帰を試します。試す際の制限時間も通常の期限まで延長します。壊れた複製や消えた複製はそのファイルだけ終了まで除外し、その他の複製I/Oエラー時は45秒間休止します。原本・複製・台帳は変更しないでください。日時を維持した上書きなどが疑われる場合も再照合が必要です。

## 再現手順

```powershell
python test_router.py -v
python bench_adaptive.py $up $model $copy block.layers.14.mlp.moe_mlp.W_down.weight
```

今回のW4A8の重みから1GiBを読みます。他の重みではテンソル名と行数を調整してください。遅延を加えるのは試験プロセスだけです。全体のSHA256照合時間は計測から外します。[結果表](RESULTS.md)では読み込みと動画全体を区別しています。
