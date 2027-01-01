# ComfyUI-ACE-Music-Reference

[English](README.md) · **日本語**

ComfyUI の **ACE Music v1 Flash** で、歌声や曲調を参考に新しい曲を作るカスタムノードです。

歌声と伴奏を別々の音源から選び、それぞれの参照区間を指定できます。\
片方だけでも使えます。

[公式ノードを使うサンプル](example_workflows/official-voice-style.json) · [インストール](#インストール) · [モデルの配置](#モデルの配置) · [従来のサンプル](example_workflows/voice-style.json)

![参照付き CLIP を公式 Generate Music へ渡し、Reference Latent、KSampler、Trim Reference をつなぐサンプル](example_workflows/official-voice-style.jpg)

## インストール

従来のノードを導入済みの場合は、このリポジトリを更新して ComfyUI を再起動すると新しい3ノードが使えます。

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

## 公式ノードで曲を作る

[official-voice-style.json](example_workflows/official-voice-style.json) をキャンバスにドラッグするか、**テンプレート → ComfyUI-ACE-Music-Reference → official-voice-style** を選びます。Flash のチェックポイントと手元の音源を選び直してください。音源は同梱していません。

### 1. 歌声と曲調を選ぶ

**Load Checkpoint** の CLIP と VAE を [**Reference CLIP**](web/docs/AceMusicReferenceClip/ja.md) につなぎます。片方だけ使う場合は、使わない音源の接続を外します。

| ファイル名の例 | 接続先 | 用意する音源 | 参照区間の例 |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | 分離済みの歌声 | 1〜9秒 |
| `style.wav` | `style_audio` | 伴奏または歌入りの曲 | 6〜24秒 |

各音源から **3〜20秒間** を選びます。開始と終了を両方 `-1` にすると自動で選びます。`reference_ranges` を **Preview as Text** につなぐと、長さを0.08秒単位にそろえた後の区間が表示されます。歌声を使う場合は、その区間の言葉だけを `voice_lyrics` に入力してください。空欄で一度実行すると、書き起こす区間をエラーで確認できます。

曲調の渡し方は、`slot` が今のプロンプト、`turn` が前の会話の例、`both` が同じ曲調を両方の方法で渡す設定です。歌声と併用するときは、まず `turn` を試してください。

### 2. 新しい曲を設定する

参照付き CLIP を **ACE Music Flash Generate Music**（`TextEncodeAceMusicFlash`）につなぎ、曲の説明、新しい歌詞、長さの上限、seed を入力します。歌声を使う場合は新しい歌詞が必要です。曲調だけでインストを作る場合は、両方の歌詞欄を空にします。参照なしで生成する別の枝には、チェックポイントの元の CLIP をつなぎます。

plan、ABC、生成パラメーター、loop depth は公式ノードで設定します。従来の設定に合わせるには、歌声ありなら **generate missing ABC** をオン、曲調だけならオフにします。楽譜を別に作る場合は、**ACE Music Flash Generate ABC**（`AceMusicFlashGenerateABC`）にも同じ参照付き CLIP と曲の設定を渡します。出力の `abc` は Generate Music の `abc` へ、`plan` は **Plan mode → use supplied plan** を選んで接続します。

### 3. サンプリングして保存する

1. Generate Music の同じ CONDITIONING を、[**Reference Latent**](web/docs/AceMusicReferenceLatent/ja.md) と **KSampler** の **positive** と **negative** につなぎます。**CFG は 1** にし、MODEL はチェックポイントから渡します。
2. Reference Latent の出力を **latent_image** に渡します。従来と同じ設定は Generate Music と同じ固定 seed、**15ステップ**、**ab3**、**simple**、**denoise 1** です。
3. KSampler の出力を [**Trim Reference**](web/docs/AceMusicReferenceTrim/ja.md) に通し、チェックポイントの VAE と一緒に **VAE Decode Audio** に渡します。**実行する** を押すと、新しい曲が `ComfyUI/output/audio/` に FLAC 形式で保存されます。

**長さの扱い**　Generate Music の `seconds` は参照と区切りの無音26フレームを含みます。未接続で構いません。Reference Latent は、曲が早く終わった場合も実際の `audio_codes` の長さを使います。先頭をマスクで保護し、Trim で同じフレーム数を取り除きます。両方の音源を使うときは先頭に歌声を置き、曲調はプロンプトに入れます。全体の上限は毎秒25フレームで **600秒**（15,000フレーム）です。上限に近い場合は新しい曲の長さが短くなります。

### 保存済みワークフロー

従来の [voice-style.json](example_workflows/voice-style.json) と [Voice & Style Reference](web/docs/AceMusicReference/ja.md) は、保存済みの入出力のまま使えます。従来ノードも内部で同じ参照処理を呼びます。

<details>
<summary>従来のワークフローとノード情報を見る</summary>

![従来の単体ノードを使ったワークフロー](docs/images/workflow.png)

![従来のノード情報](docs/images/node-info.ja.png)

</details>

## 公式ノードとの接続とテスト

今回の変更は **ComfyUI v0.50.0、PyTorch 2.10.0 の CPU 環境**で、合成音と縮小モデルを使って確認しました。GPU・本物の重みでの実行、デコード後の音質、VRAM 使用量は未確認です。

- [Flash のトークナイザーとエンコーダー](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py) には参照の入力がないため、複製した CLIP の `tokenize_with_weights`（会話形式と書き起こし）、`_plan`（歌声を含む秒数）、`_run_stage`（`MUSIC_START` を基準にした歌声 ID を bfloat16 で `FlashLM.generate_stage` へ渡す）、`encode_token_weights`（公式の秒数計算前にコードを追加）を拡張します。重みは共有し、元の CLIP のメソッドは変更しません。
- 音声トークナイザーは FlashLM の共有層、ComfyUI のプリフェッチ、一時的なバイパス LoRA を使い、MS2 はチェックポイントのデコーダーを使います。切り取りの長さは [標準 KSampler](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/nodes.py) が LATENT に保持します。関数の引数の変更や、参照情報の欠落、長さの不整合を検出するとエラーで停止します。Generate Music の CONDITIONING は1つだけ使い、KSampler を直接 Trim につないでください。
- テストはこのリポジトリで `python -m unittest discover -s tests -v` を実行します。CPU 結合テストは ComfyUI の依存パッケージを導入し、`COMFYUI_DIR` に v0.50.0 のフォルダーを指定します。`ACE_BASELINE_DIR` に変更前の別のチェックアウトを指定すると、変更前・互換ノード・新構成の3通りを比較できます。テストは一時的な重みを作り、MS2 を合成音用の簡易処理に置き換え、縮小 LM の plan と ABC は固定のテキストを使います。

## 対応環境とライセンス

ComfyUI の ACE Music 内部 API を使います。\
変更前の単体ノードは ComfyUI v0.50.0、PyTorch 2.10.0、NVIDIA L4 で確認済みです。

- [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)（[Apache-2.0](LICENSE)）をもとに、エンコーダー、区間選択、音声トークナイザー、参照用プロンプトの処理を移植しました。

- [tokenizer.py](ace_music_reference/tokenizer.py) の共有層の処理は、[ComfyUI の FlashLM.step](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py)（[GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/LICENSE)）をもとに、音声の全フレームを出力するように変更しています。

モデルには個別の利用条件があります。\
[チェックポイント](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)、[エンコーダー](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder)、[トークナイザー](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer)の配布条件を確認し、使用許可のある音源を使ってください。
