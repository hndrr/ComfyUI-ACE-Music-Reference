# ComfyUI-ACE-Music-Reference

**English** · [日本語](README.ja.md)

Generate a song in ComfyUI with **[ACE Music](https://acemusic.ai) v1 Flash**.

Use a vocal stem for the voice and a backing track for the style.\
You can use either input on its own or select a different passage from each.

[Official-node workflow](example_workflows/official-voice-style.json) · [Installation](#installation) · [Models](#models) · [Original workflow](example_workflows/voice-style.json)

![Reference CLIP to Generate Music, Reference Latent, KSampler and Trim Reference](example_workflows/official-voice-style.jpg)

## Installation

If you already installed the original node, update this repository and restart ComfyUI to see the three new nodes.

From the folder containing ComfyUI’s `main.py`, run the following command.

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

The node uses ComfyUI’s existing PyTorch installation. No extra packages are required.

## Models

Click a filename to download it.

If you already have the INT8 checkpoint, download only the **three reference files**.

| File | Purpose |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | ACE Music checkpoint for Load Checkpoint |
| [ms2_latent_encoder.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/main/ms2_latent_encoder.safetensors) | Reference audio encoder |
| [flash-audiotok-lm-lora.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-lora.safetensors) | Audio tokenizer adapter |
| [flash-audiotok-lm-projector.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-projector.safetensors) | Audio tokenizer projector |

Create any missing folders and place the files as shown below.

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

Restart ComfyUI. The node loads the reference files automatically.

## Generate with the official nodes

Open [official-voice-style.json](example_workflows/official-voice-style.json) in ComfyUI or choose **Templates → ComfyUI-ACE-Music-Reference → official-voice-style**. Select your Flash checkpoint and replace the two example filenames. No recordings are included.

### 1. Choose the references

Connect CLIP and VAE from **Load Checkpoint** to [**Reference CLIP**](web/docs/AceMusicReferenceClip.md). Connect one or both recordings. Disconnect any unused input.

| Load Audio | Input | Source | Example range |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | Isolated singing | 1–9 s |
| `style.wav` | `style_audio` | Backing track or full mix | 6–24 s |

Pick **3–20 seconds** from each file or set both times to `-1` for automatic selection. **Preview as Text** shows the actual `reference_ranges` after alignment to 0.08-second increments. For vocals, enter the words sung in that passage in `voice_lyrics`. Leave it blank and run once to see the selected range in the error before transcribing.

For style, `slot` puts the clip in the current prompt, `turn` uses a previous example and `both` does both with the same clip. Try `turn` with vocals.

The [ACE Music v1 Flash Acceptable Use Policy (Exhibit A, item 2)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236) prohibits imitating a real, identifiable singer’s or artist’s voice, name or likeness without their prior consent. For minors, consent must come from a parent or guardian. For deceased artists, it must come from the rights holder.

The policy also prohibits presenting generated content as a real person’s work or performance if they did not make it.

### 2. Describe the new song

Connect the new CLIP to **ACE Music Flash Generate Music** (`TextEncodeAceMusicFlash`). Enter the caption, new lyrics, maximum duration and seed there. Voice needs new lyrics. For a style-only instrumental leave both lyric fields empty. Use the original checkpoint CLIP on any branch that should have no reference.

The official node controls the plan, ABC, sampling parameters and loop depth. To match the original workflow, enable **generate missing ABC** with vocals and disable it for style alone. To edit the score separately, use the same reference CLIP and song settings on **ACE Music Flash Generate ABC** (`AceMusicFlashGenerateABC`). Connect its `abc` to Generate Music and its `plan` to **Plan mode → use supplied plan**.

**With a voice reference**, use only ABC generated with the same reference CLIP and the same lyrics. The score must begin with the vocal passage. Avoid handwritten ABC and scores made with the original CLIP, even if the node accepts them.

### 3. Sample and save

1. Send the same Generate Music CONDITIONING to [**Reference Latent**](web/docs/AceMusicReferenceLatent.md) and both **positive** and **negative** on **KSampler**. Keep **CFG 1**. Connect MODEL from the checkpoint.
2. Connect Reference Latent to **latent_image**. To reproduce the original settings, use the same fixed seed as Generate Music, **15 steps**, **ab3**, **simple**, **denoise 1**.
3. Send the sampled LATENT through [**Trim Reference**](web/docs/AceMusicReferenceTrim.md) to **VAE Decode Audio** with the checkpoint VAE. **Run** saves the new song as FLAC under `ComfyUI/output/audio/`.

**Timing.** At 25 frames per second, Generate Music’s `seconds` includes the reference and 26 silent frames. Leave it unconnected. Reference Latent reads the actual `audio_codes` length, including when the song ends early. The mask protects the prefix and Trim removes exactly those frames. With both inputs, only the voice is prefixed and the style goes into the prompt.

The new song is limited to **600 seconds** (15,000 frames). A plan including the vocal passage also stops at 600 seconds. With the reference and silence, `seconds` can reach 621.04. The official LM has 24,576 positions for the prompt (including ABC and voice IDs) and generated tokens together. A long score can shorten the song. A prompt that fills the table raises an error.

**Two wiring mistakes can go undetected**

- Decoding without Trim Reference leaves the reference and silence at the start of the song.
- Feeding KSampler CONDITIONING from another branch or the original CLIP can generate the song from the wrong, possibly truncated music codes.

### Existing workflows

[voice-style.json](example_workflows/voice-style.json) and the original [Voice & Style Reference](web/docs/AceMusicReference.md) node still work with their saved inputs and outputs. The original node runs the same reference steps internally.

<details>
<summary>Original workflow and Node Info</summary>

![Original single-node workflow](docs/images/workflow.png)

![Voice & Style Reference help with the ACE Music link, voice consent rules and attribution warning](docs/images/node-info.en.png)

</details>

## Integration and tests

The new workflow was tested on **ComfyUI v0.50.0 and PyTorch 2.10.0 on CPU** with synthetic audio and reduced models. GPU execution, real weights, decoded sound quality and VRAM use remain unverified for this change.

- [Flash tokenizer and encoder](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py) have no reference inputs. On the cloned CLIP only, we adapt `tokenize_with_weights` (chat markers and transcript), `_plan` (voice duration), `_run_stage` (raw voice IDs from `MUSIC_START` passed to `FlashLM.generate_stage` in bfloat16) and `encode_token_weights` (prepend codes before the official seconds calculation). The clone shares weights and leaves the original CLIP’s methods unchanged.
- The audio tokenizer supplies projected embeddings via `embed_tokens` on a private shallow LM copy. It prepares caches with ComfyUI’s `Qwen35.init_layer_caches`, `KVCacheModel` and `ModelState`, then calls the installed `FlashLM.step` once. It stops if an audio row was left unchanged or the normalized last row differs from the return value.
- The tokenizer checks the temporary bypass LoRA before `step` and after each conversion. It also verifies that all 150 adapters ran for each recording. If any were skipped, it stops and reports the affected reference and how many adapters ran. If cache allocation evicts CLIP, it reloads CLIP once. It uses ComfyUI’s `loaded_models()` and the cache patcher’s `loaded_size()` to check that the cache stayed loaded. If the LoRA or cache is lost, encoding stops.
- MS2 uses the checkpoint’s folded decoder. The [standard KSampler](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/nodes.py) retains the trim lengths in the LATENT. Incompatible calls, missing reference data and inconsistent lengths raise errors.
- Run `python -m unittest discover -s tests -v` from this repository. For the CPU integration tests, set `COMFYUI_DIR` to a v0.50.0 checkout in an environment with its dependencies. Optionally set `ACE_BASELINE_DIR` to a separate checkout of the original node for a three-way comparison. Tests create local temporary weights, use a synthetic MS2 substitute and supply deterministic plan and ABC text to the reduced LM.

## Compatibility and credits

This node uses ComfyUI’s internal ACE Music APIs.\
The original standalone implementation was verified on ComfyUI v0.50.0 with PyTorch 2.10.0 and an NVIDIA L4.

Copyright (C) 2027 hndrr

The code in this repository is licensed under [Apache-2.0](LICENSE).

- The [latent encoder](ace_music_reference/ms2.py), [passage selection](ace_music_reference/passage.py), [audio tokenizer](ace_music_reference/tokenizer.py) and [reference prompts](ace_music_reference/reference.py) include code adapted from [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash). The original code remains licensed under [Apache-2.0](LICENSES/Apache-2.0.txt).
- [ACE Music’s encoder](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/latent_encoder.py#L8-L9) ports `model.py` and `decoder.py` from mcnameface’s [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/main/ms2_latent_encoder) (Apache-2.0). The [MS2 NOTICE](LICENSES/MS2-Latent-Encoder/NOTICE) covers the weights and certain audio examples.
- [ACE Music’s tokenizer](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/audio_tokenizer.py#L5-L7) follows the prompt format in [HoppouAI’s `flash_tokenize.py`](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/flash_tokenize.py). This node uses that format for each short clip without blending overlapping windows. The [LM Audio Tokenizer NOTICE](LICENSES/LM-Audio-Tokenizer/NOTICE) credits HoppouAI for the fine-tune and scripts.
- Layer order follows [ACE Music’s `logical_layout`](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/lm_transformers.py#L48-L61). The tokenizer calls the [ComfyUI v0.50.0 `FlashLM.step` API](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py#L97-L162) to run the shared layers.

This repository does not include model weights or `flash_tokenize.py`. The [MS2 weights](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/blob/main/LICENSE-ACE-Music-v1-Flash) and [LM Audio Tokenizer release](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/LICENSE) both ship with the ACE Music v1 Flash Community License. The script has no separate license header. HoppouAI limits its release to research, learning and personal projects.\
Review the [checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash), [encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) and [tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) licenses and use audio you have permission to use.
