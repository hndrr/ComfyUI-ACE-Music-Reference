# ComfyUI-ACE-Music-Reference

[English](README.md) · **日本語**

ComfyUI の **ACE Music v1 Flash** で、歌声と曲調を参考に新しい曲を作るカスタムノードです。たとえば、歌声はボーカル音源の8秒間、曲調は別の伴奏の18秒間から取り込めます。片方だけでも使えます。

[サンプルワークフロー](example_workflows/voice-style.json) · [インストール](#インストール) · [モデルの配置](#モデルの配置) · [ノードの設定](web/docs/AceMusicReference/ja.md)

![歌声と曲調を別々の Load Audio から参照ノードに渡し、VAE Decode Audio と Save Audio で保存するワークフロー](docs/images/workflow.png)

## インストール

ComfyUI の `main.py` があるフォルダーで実行します。

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

ComfyUI の PyTorch をそのまま使います。追加の pip インストールは不要です。すでに **ACE Music Flash · Voice & Style Reference** が入っている場合は、次に進んでください。

## モデルの配置

Comfy-Org 版の INT8 チェックポイントをお使いなら、**エンコーダーとトークナイザーの計3ファイル**を追加します。ファイル名をクリックするとダウンロードできます。

| ファイル | 用途 |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | Load Checkpoint で選ぶ生成モデル |
| [ms2_latent_encoder.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/main/ms2_latent_encoder.safetensors) | 参照音源を読み取るエンコーダー |
| [flash-audiotok-lm-lora.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-lora.safetensors) | 音声トークナイザーのアダプター |
| [flash-audiotok-lm-projector.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-projector.safetensors) | 音声トークナイザーの変換用モデル |

足りないフォルダーを作り、次のように配置して ComfyUI を再起動します。参照用の3ファイルはノードが自動で読み込みます。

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

## サンプルで曲を作る

1. テンプレート一覧で **ComfyUI-ACE-Music-Reference → voice-style** を開き、左上で ACE Music のチェックポイントを選びます。インストール先の `example_workflows/voice-style.json` をキャンバスにドラッグしても開けます。
2. 2つの Load Audio で、`vocals.wav` と `style.wav` を手元の音源に差し替えます。音源は同梱していません。片方だけ使う場合は、使わない Load Audio の接続を外します。
3. 参照する区間を音源ごとに決めます。サンプルでは歌声の **1〜9秒**、伴奏の **6〜24秒** を使います。各区間の長さは **3〜20秒** です。開始と終了を両方 `-1` にすると自動で選びます。
4. `voice_lyrics` に参照区間で実際に歌っている言葉を、`lyrics` に**新しく歌わせたい歌詞**を入力します。`caption` には作りたい曲のジャンルや楽器、雰囲気を書きます。
5. **実行する** を押します。サンプルでは `ComfyUI/output/audio/` に FLAC 形式で保存されます。

## 歌声と曲調の使い分け

| 使いたいもの | 接続する音源 | 歌詞の入力 |
| --- | --- | --- |
| 歌声だけ | 分離済みのボーカル → `voice_audio` | `voice_lyrics` と `lyrics` の両方を入力します。 |
| 曲調だけ | 伴奏または歌入りの曲 → `style_audio` | `voice_lyrics` は空欄です。インストを作る場合は `lyrics` も空にします。 |
| 歌声と曲調 | 上の2つを両方接続 | `voice_lyrics` にはボーカル音源の歌詞を入力します。 |

**歌声と曲調を両方使うとき**は、音声入力を2つともつなぎ、まず `style_mode = turn` を試してください。`both` は曲調の伝え方を2通り併用する設定です。歌声の参照には `voice_audio` の接続が必要です。

歌声の分離と歌詞の書き起こしは事前に済ませてください。歌が入らないときや伴奏が弱いときは、参照区間や `seed` を変えてみてください。

参照ノードを選び、**ノード情報** を押すと、ComfyUI の中でも[各設定の説明](web/docs/AceMusicReference/ja.md)を読めます。

<details>
<summary>情報パネルの画面を見る</summary>

![音声入力と3つのテキスト欄を説明するComfyUIの情報パネル](docs/images/node-info.ja.png)

</details>

## 対応環境とライセンス

ComfyUI の ACE Music 内部 API を使います。サンプルの生成を確認した環境は ComfyUI v0.50.0、PyTorch 2.10.0、NVIDIA L4 です。

- [ACE Music v0.4.4](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/v0.4.4)（[Apache-2.0](LICENSE)）をもとに、エンコーダー、区間選択、音声トークナイザー、参照用プロンプトの処理を移植しました。
- [tokenizer.py](ace_music_reference/tokenizer.py) の共有層の処理は、[ComfyUI の FlashLM.step](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py)（[GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/LICENSE)）をもとに、音声の全フレームを出力するように変更しています。

モデルには個別の利用条件があります。[チェックポイント](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)、[エンコーダー](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder)、[トークナイザー](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer)の配布条件を確認し、使用許可のある音源を使ってください。
