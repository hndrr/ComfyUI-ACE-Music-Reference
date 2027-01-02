# ComfyUI-ACE-Music-Reference

**English** · [日本語](README.ja.md)

Generate a song in ComfyUI with **[ACE Music](https://acemusic.ai) v1 Flash**.

Use a vocal stem for the voice and a backing track for the style.

You can use either input on its own or select a different passage from each.

[3-node workflow](example_workflows/voice-style-3node.json) · [Installation](#installation) · [Models](#models)

![Reference CLIP to Generate Music, Reference Latent, KSampler and Trim Reference](example_workflows/voice-style-3node.jpg)

## Installation

From the folder containing ComfyUI’s `main.py`, run:

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

This node uses ComfyUI’s existing PyTorch installation.

No extra packages are required.

## Models

Click a filename to download it.

If you already have the INT8 checkpoint, download only the **three reference files**.

| File | Purpose |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | ACE Music checkpoint for **Load Checkpoint** |
| [ms2_latent_encoder.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/main/ms2_latent_encoder.safetensors) | Reference audio encoder |
| [flash-audiotok-lm-lora.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-lora.safetensors) | Audio tokenizer adapter |
| [flash-audiotok-lm-projector.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-projector.safetensors) | Audio tokenizer projector |

Create any missing folders and place the files as shown below:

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

Restart ComfyUI.

The reference files are loaded automatically.

## Generate with the 3-node workflow

Open [voice-style-3node.json](example_workflows/voice-style-3node.json) in ComfyUI, or choose:

**Templates → ComfyUI-ACE-Music-Reference → voice-style-3node**

Select your Flash checkpoint and replace the two example filenames.

No recordings are included.

### 1. Choose the references

Connect `CLIP` and `VAE` from **Load Checkpoint** to [**Reference CLIP**](web/docs/AceMusicReferenceClip.md).

Connect one or both recordings, and disconnect any unused input.

| Load Audio | Input | Source | Example range |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | Isolated singing | 1–9 s |
| `style.wav` | `style_audio` | Backing track or full mix | 6–24 s |

**Passage selection**

- Pick **3–20 seconds** from each file.
- Set both start and end to `-1` for automatic selection.
- Connect `reference_ranges` to **Preview as Text** to check the actual range after alignment to 0.08-second increments, excluding the separator.

For vocals, a manual `voice_end` sets an upper limit.
The node can trim a long stretch of silence or barely audible noise after a short vocal phrase.
It trims only the end, after at least 0.3 seconds of near-silence, leaving about 0.08 seconds after the last sound while preserving the minimum length.
To protect soft endings in quiet recordings, the node compares the tail with the louder parts of the passage (the 99th percentile). A single brief click has little effect on this comparison.
If the singing occupies only a tiny fraction of the passage and silence remains, move `voice_end` closer to the last word.
The start time (`voice_start`), pauses between phrases, and style passages stay unchanged.

**Vocal transcript**

- When using vocals, enter the words sung in that passage in `voice_lyrics`.
- Leave `voice_lyrics` blank and run once to see the selected range in the error message before transcribing.

**Style mode**

| Mode | Behavior |
| --- | --- |
| `slot` | Places the clip in the current prompt |
| `turn` | Uses a previous example (recommended when combining with vocals) |
| `both` | Uses both methods with the same clip |

> [!IMPORTANT]
> The [ACE Music v1 Flash Acceptable Use Policy (Exhibit A, item 2)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236) prohibits:
>
> - Imitating a real, identifiable singer’s or artist’s voice, name, or likeness without their prior consent (parent/guardian consent for minors; rights holder consent for deceased artists).
> - Presenting generated content as a real person’s work or performance if they did not make it.

### 2. Describe the new song

Connect the new `CLIP` output to **ACE Music Flash Generate Music** (`TextEncodeAceMusicFlash`).

Enter the caption, new lyrics, maximum duration, and seed there:

- **With vocals:** new lyrics are required.
- **Style-only instrumental:** leave both lyric fields empty.
- **Without references:** use the original checkpoint `CLIP` on that branch.

**ACE Music Flash Generate Music** controls the plan, ABC, sampling parameters, and loop depth.

- The recommended setting for **generate missing ABC** is **on** with a voice reference and **off** for style alone.
- To create the score separately, follow these steps.
  1. Pass the same reference `CLIP` and song settings to **ACE Music Flash Generate ABC** (`AceMusicFlashGenerateABC`).
  2. Connect its `abc` output to the `abc` input on Generate Music.
  3. Select **Plan mode → use supplied plan** on Generate Music and connect `plan`.

With the reference `CLIP`, **Generate ABC** returns a plan that follows the score’s tempo (`Q:`, in quarter notes per minute), key (`K:`), and meter numerator (`M:`).
**Generate Music** does the same for a connected score or one it generates itself.

Only the initial ABC header through the first `K:` line sets these values. Changes later in the score do not affect the plan.
Missing or unrecognized header fields leave the corresponding plan values unchanged. The node ignores tempos that are nonfinite or round to zero.
Values in a supplied plan take priority. The header fills fields left blank or set to an empty string, YAML `null`, or `N/A`.
Both nodes accept a plan written on one line, such as `{caption: test, bpm: 88}`. If applying the score would break the YAML, they keep the original plan.

> [!WARNING]
> **ABC for a voice reference**
>
> - Use only ABC generated with the same reference `CLIP` and the same lyrics.
> - The score must begin with the vocal passage.
> - Avoid handwritten ABC and scores made with the original `CLIP`, even if the node accepts them.

### 3. Sample and save

1. Send the same Generate Music `CONDITIONING` to:
   - [**Reference Latent**](web/docs/AceMusicReferenceLatent.md)
   - **KSampler** `positive` and `negative` (keep **CFG 1**)
2. Connect the checkpoint `MODEL` to **KSampler**.
3. Connect **Reference Latent** to `latent_image`.

   **Recommended KSampler settings**
   - Same fixed seed as Generate Music
   - **15 steps**, **ab3**, **simple**, **denoise 1**
4. Send the sampled `LATENT` through [**Trim Reference**](web/docs/AceMusicReferenceTrim.md) to **VAE Decode Audio** with the checkpoint `VAE`.
5. Click **Run** to save the new song as FLAC under `ComfyUI/output/audio/`.

#### Timing and length limits

- At 25 frames per second, Generate Music’s `seconds` includes the reference and 26 silent frames. Leave it unconnected.
- **Reference Latent** reads the actual `audio_codes` length, including when the song ends early.
- The noise mask protects the prefix, and **Trim Reference** removes exactly those frames.
- With both inputs, only the voice is prefixed; the style goes into the prompt.

| Limit | Value |
| --- | --- |
| New song maximum | **600 seconds** (15,000 frames) |
| Plan including vocal passage | Stops at **600 seconds** |
| Total `seconds` (with reference and silence) | Up to **621.04 seconds** |
| LM context window (prompt including ABC and voice IDs, plus generated tokens) | **24,576 positions** |

A long score can shorten the song.

A prompt that fills the context window raises an error.

> [!CAUTION]
> **Two wiring mistakes can go undetected:**
>
> - Decoding without **Trim Reference** leaves the reference and silence at the start of the song.
> - Feeding **KSampler** `CONDITIONING` from another branch or the original `CLIP` can generate the song from the wrong, possibly truncated music codes.

#### If the song stops right after the vocal passage

With `voice_audio` connected, the model can mistake the end of the passage for the end of the song.
If it emits a stop token before one second of new music (25 tokens), the node retries **only the music tokens** up to five times.
Each retry increases the music seed by one and reuses the references, plan, and ABC score.
The KSampler seed stays the same.

Reaching the requested duration or the context limit does not trigger a retry.
If all six attempts stop early, choose a seed at least 6 away from the original or select a different vocal passage.
Changing the seed by just 1 reuses five of the six music seeds.

## Integration and tests

> [!NOTE]
> Automated tests for the 3-node workflow run on CPU with synthetic audio and reduced models.

### How it integrates

- **[Flash tokenizer and encoder](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py)** have no reference inputs.

  We adapt the following methods only on the cloned `CLIP`.
  - `tokenize_with_weights` (chat markers and transcript)
  - `_plan` (voice duration)
  - `generate` (align the returned plan with the ABC header)
  - `_run_stage` (raw voice IDs from `MUSIC_START` passed to `FlashLM.generate_stage` in `bfloat16`)
  - `encode_token_weights` (align the plan for the music LM and DiT, then prepend codes before ComfyUI’s seconds calculation)

  The clone shares weights and leaves the original `CLIP`’s methods unchanged.

- **Audio tokenizer**
  - The tokenizer supplies projected embeddings via `embed_tokens` on a private shallow LM copy.
  - It prepares caches with ComfyUI’s `Qwen35.init_layer_caches`, `KVCacheModel`, and `ModelState`, then calls the installed `FlashLM.step` once.
  - It stops if an audio row was left unchanged or the normalized last row differs from the return value.

- **LoRA and cache checks**
  - The tokenizer checks that the temporary bypass LoRA is active immediately before `step` and just after converting each recording.
  - It also verifies that all 150 adapters ran for each recording. If any were skipped, it stops and reports the affected reference and how many adapters ran.
  - If cache allocation fully evicts `CLIP`, the tokenizer reloads `CLIP` once. Immediately after the reload, it checks ComfyUI’s `loaded_models()` and the cache patcher’s `loaded_size()` to confirm the cache stayed loaded.
  - If the LoRA or cache is lost, encoding stops.

- **MS2 and KSampler**
  - MS2 uses the checkpoint’s folded decoder.
  - The [standard KSampler](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/nodes.py) retains the trim lengths in the `LATENT`.
  - Incompatible calls, missing reference data, and inconsistent lengths raise errors.

### Running tests

From this repository, run:

```sh
python -m unittest discover -s tests -v
```

- For the CPU integration tests, set `COMFYUI_DIR` to a v0.50.0 checkout in an environment with its dependencies.
- The test compares the outputs of the current 3-node workflow and the all-in-one song generation node (`AceMusicReference`). Set `ACE_BASELINE_DIR` to a checkout of another version of this repository to include that version’s all-in-one node in the comparison.
- Tests create local temporary weights, use a synthetic MS2 substitute, and supply deterministic plan and ABC text to the reduced LM.

## Compatibility and credits

### Compatibility

This node uses ComfyUI’s internal ACE Music APIs.

[Issue #5](https://github.com/hndrr/ComfyUI-ACE-Music-Reference/issues/5) records generation and listening tests of the 3-node workflow with **ComfyUI v0.50.0** and **INT8** weights on an **NVIDIA L4**.

- **Voice and style together.** With the score and plan from Generate ABC, the new lyrics were audible and no reference vocals remained at the start of the song.
- **Voice only.** In one test, generation ended early even after five retries with the same passage. The workflow stopped without producing audio.
- **Style only.** The eight-second sample contained only accompaniment.

Pending checks include whether the new lyrics are audible with either reference alone, whether another bypass LoRA works alongside the reference LoRA, and whether `voice-style-3node` appears and opens in the browser’s template list.

### License and credits

Copyright (C) 2027 hndr

The code in this repository is licensed under [Apache-2.0](LICENSE).

#### Third-party code and references

- **Adapted code:** The [latent encoder](ace_music_reference/ms2.py), [passage selection](ace_music_reference/passage.py), [audio tokenizer](ace_music_reference/tokenizer.py), and [reference prompts](ace_music_reference/reference.py) include code adapted from [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash), which remains licensed under [Apache-2.0](LICENSES/Apache-2.0.txt).
- **MS2 Latent Encoder:** [ACE Music’s encoder](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/latent_encoder.py#L8-L9) ports `model.py` and `decoder.py` from mcnameface’s [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/main/ms2_latent_encoder) (Apache-2.0). See the [MS2 NOTICE](LICENSES/MS2-Latent-Encoder/NOTICE) for notices covering the weights and certain audio examples.
- **LM Audio Tokenizer:** [ACE Music’s tokenizer](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/audio_tokenizer.py#L5-L7) follows the prompt format in [HoppouAI’s `flash_tokenize.py`](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/flash_tokenize.py). This node uses that format for each short clip without blending overlapping windows. See the [LM Audio Tokenizer NOTICE](LICENSES/LM-Audio-Tokenizer/NOTICE) for HoppouAI’s fine-tune and script credits.
- **Layer order and runtime API:** Layer order follows [ACE Music’s `logical_layout`](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/lm_transformers.py#L48-L61). The tokenizer calls the [ComfyUI v0.50.0 `FlashLM.step` API](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py#L97-L162) to run the shared layers.

### Model weights and external licenses

This repository does **not** include model weights or `flash_tokenize.py`.

| Component | License / terms |
| --- | --- |
| [ACE Music v1 Flash checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash) | Review the checkpoint repository license |
| [MS2 Latent Encoder weights](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) | [ACE Music v1 Flash Community License](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/blob/main/LICENSE-ACE-Music-v1-Flash) |
| [LM Audio Tokenizer release](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) (including `flash_tokenize.py`) | The release ships with the [ACE Music v1 Flash Community License](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/LICENSE). HoppouAI limits use to **research, learning, and personal projects**. `flash_tokenize.py` has no separate license header. |

Review all upstream licenses before use, and only use audio you have permission to use.
