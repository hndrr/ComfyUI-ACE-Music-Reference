Use a singing voice, a musical style, or both to generate a new song.

## Connect the inputs

Choose ACE Music v1 Flash in **Load Checkpoint**. Connect MODEL, CLIP and VAE to this node.

Use **Load Audio** for each reference. Connect at least one of these inputs.

- `voice_audio` — isolated singing.
- `style_audio` — a backing track or full mix.

## Fill in the text fields

From top to bottom, enter the following.

1. **caption** — describe the new song, including genre, instruments and mood.
2. **lyrics** — the new words to sing. Leave blank for a style-only instrumental.
3. **voice_lyrics** — the exact words in the selected vocal passage. Leave blank if using style alone.

A voice reference requires both sets of lyrics. Prepare your vocal stem and transcript before loading the audio.

## Select 3–20 seconds

Use `voice_start` and `voice_end` for vocals. Use `style_start` and `style_end` for the arrangement.

- **1 → 9** selects eight seconds.
- **6 → -1** starts at six seconds and finds the end automatically.
- **-1 → -1** selects the passage automatically.

Set both times yourself to match a transcript.

## Style mode

- **turn** — use the style clip as a previous example. Start here for voice and style together.
- **slot** — include the clip in the current prompt.
- **both** — use both methods for the same style clip.

## Output

Set `duration` to the maximum song length in seconds. Keep `seed` fixed to compare references.

Connect **song** to **VAE Decode Audio → samples**, then connect the checkpoint’s VAE to the decoder. Send AUDIO to **Save Audio (Advanced)**. The reference passage is removed before decoding.
