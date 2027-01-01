# ACE Music Flash · Voice & Style Reference

ACE Music v1 Flash で歌声と曲調を参照し、新しい歌詞の曲を生成する ComfyUI カスタムノードです。歌声だけ、曲調だけ、両方の組み合わせで使えます。元の旋律や歌詞がそのまま残るとは限りません。

[サンプルワークフロー](voice-style.json)には、歌声の 1〜9 秒と曲調の 6〜24 秒を参照する例が入っています。入力音源とモデルの重みは各自で用意してください。

## セットアップ

ComfyUI のルートディレクトリで次のコマンドを実行します。すでに同じノードが組み込まれている環境では、二重にインストールしないでください。

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

ComfyUI に付属する Python 環境と PyTorch を使います。NVIDIA L4、ComfyUI v0.50.0、PyTorch 2.10.0 で生成を確認しました。ComfyUI の内部 API に依存するため、別バージョンでは動作が変わる場合があります。

[Comfy-Org 版のチェックポイント](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)を `models/checkpoints/` に、次の参照用の重みを `models/ace_music_v1_flash/audio-encoder/` 配下に置きます。ノードは外部への送信やダウンロードを行いません。

| 配布元 | 配置先 |
| --- | --- |
| [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) | `ms2/ms2_latent_encoder.safetensors` |
| [LM Audio Tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) | `tokenizer/flash-audiotok-lm-lora.safetensors` と `tokenizer/flash-audiotok-lm-projector.safetensors` |

配布元の利用条件と NOTICE を確認し、使用許可のある音源を選んでください。配置後に ComfyUI を再起動し、ノード検索で `ACE Music Flash · Voice & Style Reference` を選びます。

## 使い方

1. [サンプル](voice-style.json)を開き、Load Checkpoint で ACE Music v1 Flash を選択します。MODEL、CLIP、VAE は同じチェックポイントから接続します。
2. 歌声を参照する場合は、Load Audio の `vocals.wav` を手元の分離済みボーカルに差し替え、`voice_audio` に接続します。参照区間で歌っている言葉を `voice_lyrics` に入力します。伴奏の分離と歌詞の自動認識は行いません。
3. 曲調を参照する場合は、Load Audio の `style.wav` を手元の伴奏またはミックス音源に差し替え、`style_audio` に接続します。片方だけ使う場合は、使わない Load Audio を外します。
4. 各音源の `start` と `end` を秒で指定します。区間は 3～20 秒です。両方を `-1` にすると自動選択し、開始秒だけ指定すると終了位置を自動で決めます。モデルは 2 フレーム（0.08 秒）単位で処理します。
5. 新曲の説明を `caption`、新しい歌詞を `lyrics` に入力します。歌声参照の場合は新しい歌詞が必須です。`duration` は生成秒数の上限です。出力を VAE Decode Audio に接続します。

`style_mode` では、音楽トークンを参照欄に置く `slot`、前の会話として渡す `turn`、両方を使う `both` を選べます。同時参照では言語モデルに両方のトークンを渡し、音響モデルの先頭には歌声を固定します。曲調だけの場合は曲調の音源を固定します。参照部分はデコード前に取り除きます。

## テスト

Python と NumPy がある環境で、このリポジトリのルートから実行します。GPU やモデルを使わずに、参照区間の選択、入力チェック、サンプルとノードの整合性を確認できます。

```sh
python -m unittest discover -s tests -v
```

## 実装とライセンス

[ACE Music v0.4.4](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/v0.4.4) の参照処理に基づいています。`ms2.py` は同版の `acemusic/backend/pytorch/latent_encoder.py` を ComfyUI のデコーダー向けに変更し、`passage.py` は `acemusic/reference.py` の選択処理に終了秒の指定を追加しました。両ファイルの原典のライセンスは [Apache-2.0](LICENSE) です。モデルの利用条件は別途適用されます。
