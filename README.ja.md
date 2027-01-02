# ComfyUI-ACE-Music-Reference

[English](README.md) · **日本語**

ComfyUI の **[ACE Music](https://acemusic.ai) v1 Flash** で、歌声や曲調を参考に新しい曲を作るカスタムノードです。

歌声と伴奏を別々の音源から選び、それぞれの参照区間を指定できます。

片方だけでも使えます。

[3ノード構成のワークフロー](example_workflows/voice-style-3node.json) · [インストール](#インストール) · [モデルの配置](#モデルの配置)

![参照付き CLIP を Generate Music へ渡し、Reference Latent、KSampler、Trim Reference をつなぐサンプル](example_workflows/voice-style-3node.jpg)

## インストール

ComfyUI の `main.py` があるフォルダーで実行します。

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

ComfyUI の PyTorch をそのまま使います。

追加のパッケージは不要です。

## モデルの配置

ファイル名をクリックするとダウンロードできます。

INT8 チェックポイントをお持ちの場合は、**参照用の3ファイル**だけを追加します。

| ファイル | 用途 |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | **Load Checkpoint** で選ぶ生成モデル |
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

ComfyUI を再起動します。

参照用のファイルは自動で読み込まれます。

## 3ノード構成のワークフローで曲を作る

[voice-style-3node.json](example_workflows/voice-style-3node.json) をキャンバスにドラッグするか、次のメニューから開きます。

**テンプレート → ComfyUI-ACE-Music-Reference → voice-style-3node**

Flash のチェックポイントと手元の音源を選び直してください。

音源は同梱していません。

### 1. 歌声と曲調を選ぶ

**Load Checkpoint** の `CLIP` と `VAE` を [**Reference CLIP**](web/docs/AceMusicReferenceClip/ja.md) につなぎます。

片方だけ使う場合は、使わない音源の接続を外します。

| ファイル名の例 | 接続先 | 用意する音源 | 参照区間の例 |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | 分離済みの歌声 | 1〜9秒 |
| `style.wav` | `style_audio` | 伴奏または歌入りの曲 | 6〜24秒 |

**参照区間の選び方**

- 各音源から **3〜20秒間** を選びます。
- 開始と終了を両方 `-1` にすると自動で選びます。
- `reference_ranges` を **Preview as Text** につなぐと、0.08秒単位にそろえた後の区間を確認できます。区切りの無音は含みません。

歌声の終了位置を手動で指定すると、`voice_end` が上限になります。
短いフレーズの後に、無音やほとんど聞こえない雑音が長く続く場合も、末尾を短くできます。
短縮の対象は、ほぼ無音の状態が0.3秒以上続く末尾だけです。最短の区間長を確保しながら、最後の音の後に約0.08秒を残します。
静かな歌い終わりを残せるよう、末尾の音量を指定区間の音が大きい部分（音量の99パーセンタイル）と比べます。短いクリック音が一度入っても、判定にはほとんど影響しません。
歌声が指定区間のごく一部にしかなく、長い無音が残るときは、`voice_end` を歌い終わりに近づけてください。
`voice_start` とフレーズの間の休みはそのままです。曲調の参照区間には影響しません。

**歌声の書き起こし**

- 歌声を使う場合は、その区間の言葉だけを `voice_lyrics` に入力してください。
- 空欄で一度実行すると、書き起こす区間をエラーで確認できます。

**曲調の渡し方（style_mode）**

| モード | 内容 |
| --- | --- |
| `slot` | 今のプロンプトに曲調を入れる |
| `turn` | 前の会話の例として渡す（歌声と併用するときのおすすめ） |
| `both` | 同じ曲調を両方の方法で渡す |

> [!IMPORTANT]
> [ACE Music v1 Flash の利用規定（Exhibit A 第2項）](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236)では、次を禁じています。
>
> - 実在する特定の歌手やアーティストの声・名前・肖像を、本人の事前の同意なくまねること（未成年の場合は親または保護者、故人の場合は権利者の同意が必要）。
> - 実在の人が作っていない生成物を、その人の作品や実演として示すこと。

### 2. 新しい曲を設定する

参照付き `CLIP` を **ACE Music Flash Generate Music**（`TextEncodeAceMusicFlash`）につなぎ、曲の説明・新しい歌詞・長さの上限・seed を入力します。

- **歌声あり：** 新しい歌詞が必要です。
- **曲調だけのインスト：** 両方の歌詞欄を空にします。
- **参照なしで生成する別の枝：** チェックポイントの元の `CLIP` をつなぎます。

plan、ABC、生成パラメーター、loop depth は **ACE Music Flash Generate Music** で設定します。

- **generate missing ABC** は、歌声を参照するときはオン、曲調だけを参照するときはオフを推奨します。
- 楽譜を別に作る場合は、次の手順で接続します。
  1. **ACE Music Flash Generate ABC**（`AceMusicFlashGenerateABC`）に同じ参照付き `CLIP` と曲の設定を渡します。
  2. 出力の `abc` を Generate Music の `abc` につなぎます。
  3. Generate Music で **Plan mode → use supplied plan** を選び、`plan` をつなぎます。

参照付き `CLIP` を使うと、**Generate ABC** は楽譜のテンポ（`Q:` を四分音符の BPM に換算）、調（`K:`）、拍子の分子（`M:`）を反映した plan を返します。
**Generate Music** でも、入力した楽譜と内部で生成した楽譜のどちらにも同じ規則を適用します。

楽譜の先頭から最初の `K:` 行までをヘッダーとして読み取り、曲の途中の変更は反映しません。
ヘッダーに記載がない項目や、読み取れない項目は変更しません。換算や丸めの結果がゼロになるテンポや、有限の数値に変換できないテンポも無視します。
渡した plan に値があれば優先します。空欄、空文字列、YAML の `null`、`N/A` は未指定としてヘッダーの値を使います。
どちらのノードでも、`{caption: test, bpm: 88}` のように1行で書いた plan を使えます。楽譜の値を反映すると YAML が読み取れなくなる場合は、元の plan を使います。

> [!WARNING]
> **歌声を参照するときの ABC**
>
> - 同じ参照付き `CLIP` と同じ歌詞で作った ABC だけを使ってください。
> - 楽譜の先頭には参照区間も必要です。
> - 元の `CLIP` で作った ABC や手書きの ABC は、接続できても使わないでください。

### 3. サンプリングして保存する

1. Generate Music の同じ `CONDITIONING` を次につなぎます。
   - [**Reference Latent**](web/docs/AceMusicReferenceLatent/ja.md)
   - **KSampler** の `positive` と `negative`（**CFG は 1**）
2. チェックポイントの `MODEL` を **KSampler** につなぎます。
3. **Reference Latent** の出力を `latent_image` に渡します。

   KSampler の推奨設定は次のとおりです。
   - Generate Music と同じ固定 seed
   - **15ステップ**、**ab3**、**simple**、**denoise 1**
4. KSampler の出力を [**Trim Reference**](web/docs/AceMusicReferenceTrim/ja.md) に通し、チェックポイントの `VAE` と一緒に **VAE Decode Audio** に渡します。
5. **実行する** を押すと、新しい曲が `ComfyUI/output/audio/` に FLAC 形式で保存されます。

#### 長さの扱いと上限

- Generate Music の `seconds` は参照と区切りの無音26フレームを含みます。未接続で構いません。
- **Reference Latent** は、曲が早く終わった場合も実際の `audio_codes` の長さを使います。
- 先頭をマスクで保護し、**Trim Reference** で同じフレーム数を取り除きます。
- 両方の音源を使うときは先頭に歌声を置き、曲調はプロンプトに入れます。

| 項目 | 上限 |
| --- | --- |
| 新しい曲の長さ | **600秒**（毎秒25フレームで15,000フレーム） |
| 歌声を含めた plan | **600秒** で停止 |
| 参照と無音を含む `seconds` | 最大 **621.04秒** |
| LM のプロンプト（ABC と歌声 ID を含む）と生成分の合計 | **24,576トークン** |

長い楽譜などで残りのトークンが少ないと曲が短くなり、空きがない場合はエラーになります。

> [!CAUTION]
> **エラーにならない接続ミス**
>
> - **Trim Reference** を通さずにデコードすると、曲の先頭に参照音源と無音が残ります。
> - **KSampler** に別の枝や元の `CLIP` の `CONDITIONING` を渡すと、別の曲のコードが途中で切れた状態で使われることがあります。

#### 歌声の参照直後に曲が終わる場合

`voice_audio` をつなぐと、モデルが参照区間の終わりを曲の終わりと誤認することがあります。
新しい曲が1秒分（25トークン）に達する前に終了トークンが出た場合、**音楽トークンの生成だけ**を最大5回やり直します。
そのたびに音楽生成用の seed を1ずつ増やし、参照音源・構成・楽譜と KSampler の seed はそのまま使います。

指定した長さやモデルのトークン上限に達した場合は再試行しません。
全6回が早期終了したら、元の値から6以上離れた seed を選ぶか、歌声の参照区間を変えてください。
seed を1だけずらすと、6回中5回は前回と同じ音楽生成用の seed を使います。

## 内部の接続とテスト

> [!NOTE]
> 3ノード構成の自動テストは、CPU 上で合成音と縮小モデルを使って実行します。

### 内部の接続方法

- **[Flash のトークナイザーとエンコーダー](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py)** には参照の入力がないため、複製した `CLIP` で次を拡張します。
  - `tokenize_with_weights`（会話形式と書き起こし）
  - `_plan`（歌声を含む秒数）
  - `generate`（出力する plan に ABC ヘッダーを反映）
  - `_run_stage`（`MUSIC_START` を基準にした歌声 ID を `bfloat16` で `FlashLM.generate_stage` へ渡す）
  - `encode_token_weights`（音楽 LM と DiT に渡す plan に楽譜の情報を反映し、ComfyUI 側の秒数計算前にコードを追加）

  重みは共有し、元の `CLIP` のメソッドは変更しません。

- **音声トークナイザー**
  - 参照専用に LM を浅く複製し、`embed_tokens` から音声を含む埋め込みを渡します。
  - ComfyUI の `Qwen35.init_layer_caches`、`KVCacheModel`、`ModelState` でキャッシュを用意し、ComfyUI の `FlashLM.step` を1回呼びます。
  - 音声の各行がその場で更新され、正規化した最終行が戻り値と一致することを確認します。この前提が崩れた場合は停止します。

- **LoRA とキャッシュの確認**
  - `step` の直前と各音源の変換直後に、参照用のバイパス LoRA が有効かを確認します。
  - 音源ごとに150個のアダプターすべてが実行されたかも確認し、足りなければ対象の音源と実行数を示して停止します。
  - キャッシュの準備で `CLIP` が完全に降ろされた場合は、`CLIP` を1回だけ再読み込みします。その直後に、ComfyUI の `loaded_models()` とキャッシュ側の `loaded_size()` でキャッシュが残っているかを確認します。
  - LoRA かキャッシュを維持できなければ停止します。

- **MS2 と KSampler**
  - MS2 はチェックポイントのデコーダーを使います。
  - [KSampler](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/nodes.py) が切り取りの長さを `LATENT` に保持します。
  - 必要な引数を渡せない場合や、参照情報の欠落、長さの不整合を検出した場合はエラーで停止します。

### テストの実行

このリポジトリで次を実行します。

```sh
python -m unittest discover -s tests -v
```

- CPU 結合テストは、ComfyUI の依存パッケージを導入し、`COMFYUI_DIR` に v0.50.0 のフォルダーを指定します。
- 現在の3ノード構成の出力と、曲の生成まで行う統合ノード `AceMusicReference` の出力を比較します。`ACE_BASELINE_DIR` にこのリポジトリの別の版をチェックアウトしたフォルダーを指定すると、その版の統合ノードの出力も比較します。
- テストは一時的な重みを作り、MS2 を合成音用の簡易処理に置き換え、縮小 LM の plan と ABC は固定のテキストを使います。

## 対応環境とライセンス

### 対応環境

ComfyUI の ACE Music 内部 API を使います。

**NVIDIA L4** 上で **ComfyUI v0.50.0** と **INT8** の重みを使い、3ノード構成で曲を生成して試聴しました（[Issue #5](https://github.com/hndrr/ComfyUI-ACE-Music-Reference/issues/5)）。

- **歌声と曲調**を併用し、Generate ABC の楽譜と構成を渡すと、冒頭に参照の歌声は残らず、新しい歌詞が聞き取れました。
- **歌声のみ**では、同じ参照区間で5回再試行しても早期終了が続き、音声を出力せずに停止した例があります。
- **曲調のみ**で試聴した8秒間は伴奏だけでした。

歌声か曲調の片方だけを参照して新しい歌詞が聞き取れるか、別のバイパス LoRA を併用できるか、ブラウザのテンプレート一覧に `voice-style-3node` が表示されて開けるかは未確認です。

### ライセンスとクレジット

Copyright (C) 2027 hndr

このリポジトリのコードは [Apache-2.0](LICENSE) で配布します。

#### 移植元・参照元

- **移植したコード：** [エンコーダー](ace_music_reference/ms2.py)、[区間選択](ace_music_reference/passage.py)、[音声トークナイザー](ace_music_reference/tokenizer.py)、[参照用プロンプト](ace_music_reference/reference.py)には、[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) から移植したコードが含まれます。元のコードには引き続き [Apache-2.0](LICENSES/Apache-2.0.txt) が適用されます。
- **MS2 Latent Encoder：** [ACE Music のエンコーダー](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/latent_encoder.py#L8-L9)は、mcnameface の [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/main/ms2_latent_encoder) の `model.py` と `decoder.py`（Apache-2.0）を移植したものです。重みと一部のサンプル音源については [MS2 の NOTICE](LICENSES/MS2-Latent-Encoder/NOTICE) を参照してください。
- **LM Audio Tokenizer：** [ACE Music の音声トークナイザー](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/audio_tokenizer.py#L5-L7)は、HoppouAI の [`flash_tokenize.py`](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/flash_tokenize.py) のプロンプト形式に従っています。このノードも同じ形式を使い、短い参照区間を一度に処理するため、重なり合う区間を合成する処理は移植していません。[LM Audio Tokenizer の NOTICE](LICENSES/LM-Audio-Tokenizer/NOTICE) には、HoppouAI が追加学習とスクリプトの作成を行ったと記載されています。
- **共有層の順序と API：** 共有層の順序は [ACE Music の `logical_layout`](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/lm_transformers.py#L48-L61) に従い、処理は [ComfyUI v0.50.0 の `FlashLM.step` API](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py#L97-L162) を呼び出します。

### モデルの重みと外部ファイルのライセンス

モデルの重みと `flash_tokenize.py` はこのリポジトリに同梱していません。

| 対象 | ライセンス・条件 |
| --- | --- |
| [ACE Music v1 Flash チェックポイント](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash) | 配布元のライセンスを確認してください |
| [MS2 Latent Encoder の重み](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) | [ACE Music v1 Flash Community License](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/blob/main/LICENSE-ACE-Music-v1-Flash) |
| [LM Audio Tokenizer の配布物](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer)（`flash_tokenize.py` を含む） | [ACE Music v1 Flash Community License](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/LICENSE)が付属します。HoppouAI は用途を**研究・学習・個人プロジェクト**に限定しています。`flash_tokenize.py` のファイル内に個別のライセンス表記はありません。 |

利用前に各配布元のライセンスを確認し、使用許可のある音源を使ってください。
