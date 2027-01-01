# ComfyUI-ACE-Music-Reference

**English** · [日本語](README.ja.md)

Generate a new song with **ACE Music v1 Flash** in ComfyUI. Use a vocal stem for the singing voice, a second track for the arrangement, or either one on its own. Each input has its own start and end times.

[Example workflow](example_workflows/voice-style.json) · [Installation](#installation) · [Models](#models) · [Node guide](web/docs/AceMusicReference.md)

![ComfyUI workflow with a vocal stem and a backing track feeding the reference node, followed by VAE Decode Audio and Save Audio](docs/images/workflow.png)

## Installation

Run this command from the folder that contains ComfyUI’s `main.py`.

```sh
git clone https://github.com/hndrr/ComfyUI-ACE-Music-Reference.git custom_nodes/ComfyUI-ACE-Music-Reference
```

The node uses ComfyUI’s existing PyTorch installation. No additional pip packages are required. If your installation already includes **ACE Music Flash · Voice & Style Reference**, skip this step.

## Models

Already using the Comfy-Org INT8 checkpoint? Keep it in `models/checkpoints/` and download just the three reference files. Click a filename to download it.

| File | Purpose |
| --- | --- |
| [ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors) | ACE Music checkpoint for Load Checkpoint |
| [ms2_latent_encoder.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/main/ms2_latent_encoder.safetensors) | Reference audio encoder |
| [flash-audiotok-lm-lora.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-lora.safetensors) | Audio tokenizer adapter |
| [flash-audiotok-lm-projector.safetensors](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/main/flash-audiotok-lm-projector.safetensors) | Audio tokenizer projector |

Create the folders below if needed, then restart ComfyUI. The node loads the three reference files automatically.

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

## Generate your first song

1. Open **ComfyUI-ACE-Music-Reference → voice-style** in the template browser. You can also drag `example_workflows/voice-style.json` from the installed folder onto the canvas. Select the ACE Music checkpoint in the top-left node.
2. Replace `vocals.wav` and `style.wav` with your own audio. These filenames are placeholders. Disconnect the unused Load Audio node if you only want one reference.
3. Match the time ranges to your files. The example takes **1–9 seconds** from the vocal and **6–24 seconds** from the backing track. Select **3–20 seconds** from each file, or set both times to `-1` for automatic selection.
4. Enter the words from the vocal excerpt in `voice_lyrics`. Enter the **new** lyrics in `lyrics` and describe the song in `caption`.
5. Click **Run**. The example saves a FLAC file in `ComfyUI/output/audio/`.

## Choose your references

| Goal | Connect | Lyrics |
| --- | --- | --- |
| Singing voice | Isolated vocals → `voice_audio` | Fill in both `voice_lyrics` and `lyrics`. |
| Musical style | Instrumental or full mix → `style_audio` | Leave `voice_lyrics` blank. For an instrumental, leave `lyrics` blank too. |
| Voice and style | Connect both inputs | Use the words from the vocal stem for `voice_lyrics`. |

For voice and style together, connect both audio inputs and start with `style_mode = turn`. The `both` setting combines two ways of sending the style track to the model. It does not enable the vocal input.

Prepare the vocal stem and its transcript before loading the audio. If the voice drops out or the backing track is too quiet, try a different passage or seed.

For the [full node guide](web/docs/AceMusicReference.md) in ComfyUI, select the reference node and click **Node Info**.

<details>
<summary>Show the Info panel</summary>

![ComfyUI Info panel showing the audio inputs and the three text fields](docs/images/node-info.en.png)

</details>

## Compatibility and credits

This node uses ComfyUI’s internal ACE Music APIs. The example ran on ComfyUI v0.50.0 with PyTorch 2.10.0 and an NVIDIA L4.

- [ACE Music v0.4.4](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/v0.4.4) ([Apache-2.0](LICENSE)) provides the basis for the latent encoder, passage selection, audio tokenizer and reference prompts.
- The shared layers in [tokenizer.py](ace_music_reference/tokenizer.py) follow [ComfyUI’s FlashLM.step](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/comfy/text_encoders/ace_music_flash.py) ([GPL-3.0](https://github.com/Comfy-Org/ComfyUI/blob/v0.50.0/LICENSE)), adapted to return all audio frames.

Model terms are separate. Review the [checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash), [encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) and [tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) licenses and use audio you have permission to use.
