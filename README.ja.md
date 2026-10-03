# ComfyUI-TBDub（日本語の概要）

**既存の動画を、新しい音声で吹き替え（口の動きを付け替え）る処理を、ComfyUI上でローカルに実行します。**

[TBDub](https://github.com/TaoLiveAIGC/TBDub)（TaoLiveAIGC、Apache-2.0）の非公式コミュニティ統合です。TBDubの作者とは
関係がありません。詳細は英語の [README.md](README.md) を正とします。

- 何をするか：人物が映った動画と新しい音声を入力し、口元を新しい音声に合わせて再生成します（人物・姿勢・背景は維持）。
  翻訳・音声合成・声のクローンは行いません（音声は自分で用意します）。1枚の画像から動画を作る機能でもありません。
- ノード：TBDub Generate（VIDEO + AUDIO → VIDEO）、TBDub Preprocess（顔クロップのプレビュー、CPUのみ）、
  TBDub Runtime（ランタイムとメモリ・デコードモードの選択）、TBDub Doctor（環境診断）。
- 方式：公式 V1.1 Student（2ステップ、512x512、25fps）。`full_frame` は MediaPipe（CPU）で顔を検出し、
  512x512で吹き替えて元のフレームへ貼り戻します。出力の音声は新しい音声を丸ごと（AAC）使い、元動画の音声は使いません。
- 実行環境：ComfyUIとは別のPython環境（ランタイム）で、固定したTBDubのコミットと重みを使います。
  ジョブごとに1プロセスで、Windowsでは Job Object に入れて起動・停止します。サンドボックスではありません。

## 検証環境と結果（v0.1.0）

Windows 11、ComfyUI v0.38.0、RTX 5090 32GB、RAM 64GB。デモ（1280x720、新しい音声5.06秒→126フレーム）は
ランタイム内98秒、プロセスのピークメモリ13.0 GiB。公式 `inference.py` と同じ入力・同じパッチで比較し、最終latentと
エンコード前の全フレームが一致しました（切り抜き1クリップ／2クリップ、フルフレーム）。

検証マシンでは他のアプリがWindowsのコミット約70 GiBを使っていたため、公式の「全部GPU常駐」「--cpu-offload」「公式の
最終VAEデコード」はメモリ規則（上限の95%−2 GiB以内でのみ開始、95%が5秒続けば自分のジョブだけ停止）に収まりませんでした。
そこで明示的なオプションを追加しています（上流のファイルは書き換えず、実行時に適用し、毎回レポートに記録）：

| | 内容 | 結果への影響 |
| --- | --- | --- |
| P1 | safetensorsを通常のファイル読み込みで読む（Windowsでは12.6GBのファイル全体がコピーオンライトでマップされ、コミットが+11.8 GiB増えるため） | なし（同一バイト） |
| P2 `memory_mode=stream`（既定） | DiTの重みを層ごとにファイルから読み込む | なし（独立した層ごとの評価とビット一致） |
| P3 | MediaPipe 0.10.21がWindowsで絶対パスの.taskを開けない問題の回避 | なし |
| P4 `decode_mode=frame_chunks` | VAEデコーダの3D畳み込みを1フレームずつ実行（デコードのメモリ約半分） | 公式デコードとビット一致しない：最大差4/255、平均約0.2/255 |

`decode_mode=official`（ノードの既定）と `memory_mode=resident` は、検証マシンではエンドツーエンドで実行していません。

## 導入

1. ランタイム（Python 3.10 + CUDA版torch + TBDubのチェックアウト + 重み + ffmpeg/ffprobe）：[docs/SETUP.md](docs/SETUP.md)
2. このリポジトリを `ComfyUI/custom_nodes/` へ clone（ComfyUI側に追加パッケージは不要）
3. `examples/tbdub.runtimes.example.json` を `ComfyUI/user/tbdub.runtimes.json` にコピーし、絶対パスを記入
4. ComfyUIを再起動 → TBDub Doctor → `workflows/api/tbdub_dub_video.json`

制限：1人の顔のみ（複数の顔は既定で拒否）、25fps以外は変換（または拒否）、音声より短い動画は既定で拒否、既定の上限は
音声20秒・1920x1080・750フレーム・1GiB。口の動きを音声付きで人が確認する評価は未実施です（HUMAN_AUDIO_REVIEW_PENDING）。

デモ素材はすべてAI生成（架空の人物・合成音声）です。権利のある動画だけを吹き替え、合成メディアであることを明示してください。
