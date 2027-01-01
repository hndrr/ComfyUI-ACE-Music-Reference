# ComfyUI-ACE-Music-Reference

**English** · [日本語](README.ja.md)

Generate a song in ComfyUI with **[ACE Music](https://acemusic.ai) v1 Flash**.

Use a vocal stem for the voice and a backing track for the style.\
You can use either input on its own or select a different passage from each.

[Example workflow](example_workflows/voice-style.json) · [Installation](#installation) · [Models](#models) · [Node guide](web/docs/AceMusicReference.md)

![ComfyUI workflow with a vocal stem and a backing track feeding the reference node, followed by VAE Decode Audio and Save Audio](docs/images/workflow.png)

## Installation

Already have **ACE Music Flash · Voice & Style Reference**? Skip to [Models](#models).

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

## Generate your first song

### 1. Open the workflow

Go to **Templates → ComfyUI-ACE-Music-Reference → voice-style**.\
You can also drag `example_workflows/voice-style.json` onto the canvas.

Select the ACE Music checkpoint in **Load Checkpoint**.

### 2. Choose your audio

Replace the example filenames with your own audio. No recordings are included.

| Load Audio | Input | Source | Example range |
| --- | --- | --- | --- |
| `vocals.wav` | `voice_audio` | Isolated singing | 1–9 s |
| `style.wav` | `style_audio` | Backing track or full mix | 6–24 s |

Disconnect any unused input. If you use both, start with `style_mode = turn`.

> The `both` setting sends the same style clip to the model in two ways.\
> To use voice and style together, connect both audio inputs.

Pick **3–20 seconds** from each file.\
Set both start and end to `-1` for automatic selection.

### 3. Fill in the text fields

The reference node has three text boxes, in this order.

| Field | What to enter |
| --- | --- |
| `caption` | Genre, instruments and mood of the new song |
| `lyrics` | New words for the singer |
| `voice_lyrics` | Exact words sung in the selected vocal passage |

**Voice reference** — Prepare the vocal stem and transcript first. Fill in both lyric fields.

The [ACE Music v1 Flash Acceptable Use Policy (Exhibit A, item 2)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236) prohibits imitating a real, identifiable singer’s or artist’s voice, name or likeness without their prior consent. For minors, consent must come from a parent or guardian. For deceased artists, it must come from the rights holder.

The policy also prohibits presenting generated content as a real person’s work or performance if they did not make it.

**Style only** — Leave `voice_lyrics` blank. For an instrumental, leave `lyrics` blank too.

### 4. Run and save

Set `duration` to the maximum length in seconds and click **Run**.\
The workflow saves a FLAC file in `ComfyUI/output/audio/`.

**Reference ranges (seconds)** shows the start and end times used for each input.\
In your own workflow, connect `reference_ranges` to **Preview as Text**.

> **Need the words for an automatically selected passage?**\
> Set `voice_start` and `voice_end` to `-1`. Fill in `caption` and `lyrics`, leave `voice_lyrics` blank and click **Run**.\
> The node stops before generation and shows the selected times in the error message.\
> Transcribe just the `voice` passage into `voice_lyrics` and run again.

If the voice or backing track is hard to hear, try another passage or seed.

## Node guide

Select the reference node and click **Node Info** to open the [settings guide](web/docs/AceMusicReference.md).

<details>
<summary>Show the Info panel</summary>

![ComfyUI Info panel showing the audio inputs and the three text fields](docs/images/node-info.en.png)

</details>

## Compatibility and credits

This node uses ComfyUI’s internal ACE Music APIs.\
Verified on ComfyUI v0.50.0 with PyTorch 2.10.0 and an NVIDIA L4.

Copyright (C) 2027 hndrr

This project as a whole is distributed under the [GNU General Public License, version 3](LICENSE) (`GPL-3.0-only`).

- The [latent encoder](ace_music_reference/ms2.py), [passage selection](ace_music_reference/passage.py), [audio tokenizer](ace_music_reference/tokenizer.py) and [reference prompts](ace_music_reference/nodes.py) include code adapted from [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash). The original code remains licensed under [Apache-2.0](LICENSES/Apache-2.0.txt).
- [ACE Music’s encoder](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/latent_encoder.py#L8-L9) ports `model.py` and `decoder.py` from mcnameface’s [MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/tree/main/ms2_latent_encoder) (Apache-2.0). The [MS2 NOTICE](LICENSES/MS2-Latent-Encoder/NOTICE) covers the weights and certain audio examples.
- [ACE Music’s tokenizer](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.4.4/acemusic/backend/pytorch/audio_tokenizer.py#L5-L7) follows the prompt format in [HoppouAI’s `flash_tokenize.py`](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/flash_tokenize.py). This node uses that format for each short clip without blending overlapping windows. The [LM Audio Tokenizer NOTICE](LICENSES/LM-Audio-Tokenizer/NOTICE) credits HoppouAI for the fine-tune and scripts.
- The shared-layer loop in the tokenizer is adapted from [`FlashLM.step` in ComfyUI v0.50.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py#L97-L162) ([GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/LICENSE)). We modified the loop to return all audio frames in one pass.

This repository does not include model weights or `flash_tokenize.py`. The [MS2 weights](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/blob/main/LICENSE-ACE-Music-v1-Flash) and [LM Audio Tokenizer release](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/blob/main/LICENSE) both ship with the ACE Music v1 Flash Community License. The script has no separate license header. HoppouAI limits its release to research, learning and personal projects.\
Review the [checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash), [encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) and [tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) licenses and use audio you have permission to use.
