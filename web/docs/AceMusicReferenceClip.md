Use a vocal stem, a style recording, or both with ComfyUI’s [ACE Music](https://acemusic.ai) Flash nodes (`TextEncodeAceMusicFlash` and `KSampler`).

## Connect

1. Send `CLIP` and `VAE` from the same ACE Music v1 Flash checkpoint to this node.
2. Connect **Load Audio** to `voice_audio` for isolated singing or `style_audio` for a backing track or full mix. Disconnect any unused input.
3. Send **clip** to **ACE Music Flash Generate Music**. Enter the new caption, lyrics, duration, and seed there.
   - Use the original checkpoint `CLIP` for an independent song without references.
4. Send **reference_ranges** to **Preview as Text** to see the source times in seconds.

## Choose the passages

- Set start and end in seconds for each input (for example, `1` and `9`).
- Pick **3–20 seconds**.
- Use `-1` for both to select automatically, or only for the end to find a stop after your chosen start.
- Displayed ranges follow the actual 0.08-second alignment and exclude the separator.

For vocals, a manual `voice_end` sets an upper limit.
The node can trim a long stretch of silence or barely audible noise after a short vocal phrase.
It trims only the end, after at least 0.3 seconds of near-silence, leaving about 0.08 seconds after the last sound while preserving the minimum length.
To protect soft endings in quiet recordings, the node compares the tail with the louder parts of the passage (the 99th percentile). A single brief click has little effect on this comparison.
If the singing occupies only a tiny fraction of the passage and silence remains, move `voice_end` closer to the last word.
The start time (`voice_start`), pauses between phrases, and style passages stay unchanged.

### Vocal transcript

With vocals, put only the words sung in the selected passage in **voice_lyrics**.

1. To check the automatically selected passage first, leave **voice_lyrics** blank and run once.
2. Transcribe the passage shown in the error message, enter the new lyrics, and run again.

### Acceptable use notice

The [ACE Music v1 Flash Acceptable Use Policy (Exhibit A, item 2)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236) prohibits:

- Imitating a real, identifiable singer’s or artist’s voice, name, or likeness without their prior consent (parent/guardian consent for minors; rights holder consent for deceased artists).
- Presenting generated content as a real person’s work or performance if they did not make it.

## Style and score

- **slot** inserts the style in the current prompt.
- **turn** adds a previous example. Try this when using both recordings.
- **both** applies both methods to the same style recording.

The recommended setting for **generate missing ABC** is **on** with a voice reference and **off** for style alone.

For separate scoring:

1. Connect the same `CLIP` and song settings to **ACE Music Flash Generate ABC**.
2. Connect its `abc` and `plan` to **Generate Music** under **use supplied plan**.

With the reference `CLIP`, **Generate ABC** returns a plan that follows the score’s tempo (`Q:`, in quarter notes per minute), key (`K:`), and meter numerator (`M:`).
**Generate Music** does the same for a connected score or one it generates itself.

Only the initial ABC header through the first `K:` line sets these values. Changes later in the score do not affect the plan.
Missing or unrecognized header fields leave the corresponding plan values unchanged. The node ignores tempos that are nonfinite or round to zero.
Values in a supplied plan take priority. The header fills fields left blank or set to an empty string, YAML `null`, or `N/A`.
Both nodes accept a plan written on one line, such as `{caption: test, bpm: 88}`. If applying the score would break the YAML, they keep the original plan.

**ABC for a voice reference**

- Use only ABC generated with the same reference `CLIP` and the same lyrics.
- The score must begin with the vocal passage.
- Avoid handwritten ABC and scores made with the original `CLIP`, even if the node accepts them.

Send Generate Music conditioning to **ACE Music Flash Reference Latent** and **KSampler**.

With a voice reference, a stop token in the first second of new music triggers up to five retries.
Each retry increments only the music seed by one.
If all six attempts stop early, choose a seed at least 6 away from the original or select a different vocal passage.
Changing the seed by just 1 reuses five of the six music seeds.
