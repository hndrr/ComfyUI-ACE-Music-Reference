# ComfyUI-ACE-Music-Reference

[English](README.md) · **日本語**

ComfyUI の **[ACE Music](https://acemusic.ai) v1 Flash** で、歌声や曲調を参考に新しい曲を作るカスタムノードです。

歌声と伴奏を別々の音源から選び、それぞれの参照区間を指定できます。\
片方だけでも使えます。

[サンプルワークフロー](example_workflows/voice-style.json) · [インストール](#インストール) · [モデルの配置](#モデルの配置) · [ノードの設定](web/docs/AceMusicReference/ja.md)

![歌声と曲調を別々の Load Audio から参照ノードに渡し、VAE Decode Audio と Save Audio で保存するワークフロー](docs/images/workflow.png)

## インストール

すでに **ACE Music Flash · Voice & Style Reference** が入っている場合は、[モデルの配置](#モデルの配置)へ進んでください。

ComfyUI の `main.py` があるフォルダーで実行します。

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

ComfyUI の PyTorch をそのまま使います。追加のパッケージは不要です。

## モデルの配置

ファイル名をクリックするとダウンロードできます。

INT8 チェックポイントをお持ちの場合は、**参照用の3ファイル**だけを追加します。

| ファイル | 用途 |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | Load Checkpoint で選ぶ生成モデル |
| [ms2_latent_encoder.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/main/ms2_latent_encoder.safetensors) | 参照音源を読み取るエンコーダー |
| [flash-audiotok-lm-lora.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-lora.safetensors) | 音声トークナイザーのアダプター |
| [flash-audiotok-lm-projector.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-projector.safetensors) | 音声トークナイザーの変換用モデル |

足りないフォルダーを作り、次のように配置します。

```text
ComfyUI/models/
├── checkpoints/
│   └── ace_music_v1_flash_int8_convrot.safetensors
└── ace_music_v1_flash/
    └── audio-encoder/
        ├── ms2/
        │   └── ms2_latent_encoder.safetensors
        └── tokenizer/
            ├── flash-audiotok-lm-lora.safetensors
            └── flash-audiotok-lm-projector.safetensors
```

ComfyUI を再起動します。参照用のファイルは自動で読み込まれます。

## サンプルで曲を作る

### 1. ワークフローを開く

**テンプレート → ComfyUI-ACE-Music-Reference → voice-style** を選びます。\
`example_workflows/voice-style.json` をキャンバスにドラッグしても開けます。

左上の **Load Checkpoint** で ACE Music のチェックポイントを選びます。

### 2. 音源と参照区間を選ぶ

**Load Audio** で手元の音源を選びます。音源は同梱していません。

| ファイル名の例 | 接続先 | 用意する音源 | 参照区間の例 |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | 分離済みの歌声 | 1〜9秒 |
| `style.wav` | `style_audio` | 伴奏または歌入りの曲 | 6〜24秒 |

片方だけ使う場合は、使わない音源の接続を外します。\
両方使う場合は、まず `style_mode = turn` を試してください。

> `style_mode` の `both` は、同じ曲調を2通りの方法でモデルに渡す設定です。\
> 歌声と曲調を両方使うには、音声入力を2つともつなぎます。

各音源から **3〜20秒間** を選びます。\
開始と終了を両方 `-1` にすると、区間を自動で選びます。

### 3. テキストを入力する

中央のノードにある3つの欄に、上から順に入力します。

| 入力欄 | 入力する内容 |
| --- | --- |
| `caption` | 作りたい曲のジャンル、楽器、雰囲気 |
| `lyrics` | 新しく歌わせたい歌詞 |
| `voice_lyrics` | 参照区間で実際に歌っている言葉 |

**歌声を使う場合**\
歌声の分離と書き起こしを済ませ、両方の歌詞を入力します。

[ACE Music v1 Flash の利用規定（Exhibit A 第2項）](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236)では、実在する特定の歌手やアーティストの声・名前・肖像を、本人の事前の同意なくまねることを禁じています。未成年の場合は親または保護者、故人の場合は権利者の同意が必要です。

また、実在の人が作っていない生成物を、その人の作品や実演として示すことも禁じています。

**曲調だけを使う場合**\
`voice_lyrics` は空欄にします。インストを作る場合は `lyrics` も空にします。

### 4. 実行して保存する

`duration` に曲の長さの上限を秒で入力し、**実行する** を押します。\
`ComfyUI/output/audio/` に FLAC 形式で保存されます。

右側の **Reference ranges (seconds)** に、歌声と曲調に使った区間の開始・終了秒が表示されます。\
自分のワークフローでは、`reference_ranges` を **Preview as Text** につなぎます。

> **自動選択された歌声を先に書き起こすには**\
> `voice_start` と `voice_end` を両方 `-1` にします。\
> `caption` と `lyrics` を入力し、`voice_lyrics` を空欄にして実行します。\
> 生成前に処理が止まり、エラーメッセージに参照区間が表示されます。\
> `voice` の区間だけを `voice_lyrics` に書き起こして、もう一度実行します。

歌声や伴奏が弱いときは、参照区間や `seed` を変えてみてください。

## ノードの設定

中央のノードを選び、**ノード情報** を押すと、[各設定の説明](web/docs/AceMusicReference/ja.md)を読めます。

<details>
<summary>情報パネルの画面を見る</summary>

![音声入力と3つのテキスト欄を説明するComfyUIの情報パネル](docs/images/node-info.ja.png)

</details>

## 対応環境とライセンス

ComfyUI の ACE Music 内部 API を使います。\
動作確認環境は ComfyUI v0.50.0、PyTorch 2.10.0、NVIDIA L4 です。

Copyright (C) 2027 hndrr

このプロジェクト全体を [GNU General Public License バージョン 3](LICENSE)（`GPL-3.0-only`）で配布します。

- [エンコーダー](ace_music_reference/ms2.py)、[区間選択](ace_music_reference/passage.py)、[音声トークナイザー](ace_music_reference/tokenizer.py)、[参照用プロンプト](ace_music_reference/nodes.py)には、[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) から移植したコードが含まれます。元のコードには引き続き [Apache-2.0](LICENSES/Apache-2.0.txt) が適用されます。
- [ACE Music のエンコーダー](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/latent_encoder.py#L8-L9)は、mcnameface の [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/main/ms2_latent_encoder) の `model.py` と `decoder.py`（Apache-2.0）を移植したものです。[MS2 の NOTICE](LICENSES/MS2-Latent-Encoder/NOTICE) は重みと一部のサンプル音源に関する表示です。
- [ACE Music の音声トークナイザー](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/audio_tokenizer.py#L5-L7)は、HoppouAI の [`flash_tokenize.py`](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/flash_tokenize.py) のプロンプト形式に従っています。このノードも同じ形式を使います。短い参照区間を一度に処理するため、重なり合う区間を合成する処理は移植していません。[LM Audio Tokenizer の NOTICE](LICENSES/LM-Audio-Tokenizer/NOTICE) には、HoppouAI が追加学習とスクリプトの作成を行ったと記載されています。
- 音声トークナイザーの共有層の処理は、[ComfyUI v0.50.0 の `FlashLM.step`](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py#L97-L162)（[GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/LICENSE)）をもとに、1回の処理で音声の全フレームを出力するように変更しました。

モデルの重みと `flash_tokenize.py` は同梱していません。[MS2 の重み](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/blob/main/LICENSE-ACE-Music-v1-Flash)と [LM Audio Tokenizer の配布物](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/LICENSE)には、いずれも ACE Music v1 Flash Community License が付属します。`flash_tokenize.py` に個別のライセンス表記はありません。HoppouAI は LM Audio Tokenizer の用途を研究・学習・個人プロジェクトに限定しています。\
[チェックポイント](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)、[エンコーダー](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder)、[トークナイザー](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer)の配布条件を確認し、使用許可のある音源を使ってください。
