Generate a song with [ACE Music](https://acemusic.ai) using a voice, a musical style, or both.

## Connect the inputs

1. Select ACE Music v1 Flash in **Load Checkpoint**.
2. Connect `MODEL`, `CLIP`, and `VAE` to this node.
3. Add **Load Audio** for each reference.

Connect one or both inputs:

- `voice_audio` — isolated vocals
- `style_audio` — backing track or full mix

## Text fields

Fill these in from top to bottom:

1. **caption** — Describe the genre, instruments, and mood.
2. **lyrics** — Write the words for the new song.
3. **voice_lyrics** — Enter the exact words in the vocal clip.

- For a voice reference, fill in both lyric fields.
- For a style-only instrumental, leave both blank.

### Acceptable use notice

The [ACE Music v1 Flash Acceptable Use Policy (Exhibit A, item 2)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236) prohibits:

- Imitating a real, identifiable singer’s or artist’s voice, name, or likeness without their prior consent (parent/guardian consent for minors; rights holder consent for deceased artists).
- Presenting generated content as a real person’s work or performance if they did not make it.

## Select 3–20 seconds

- Vocals — `voice_start` and `voice_end`
- Style — `style_start` and `style_end`

Times are in seconds from the start of each file:

- **1 → 9** selects up to eight seconds.
- **6 → -1** starts at six seconds and finds the end automatically.
- **-1 → -1** selects the passage automatically.

Set both times to match the words in `voice_lyrics`.

For vocals, a manual `voice_end` sets an upper limit.
The node trims near-silence only if it lasts at least 0.3 seconds at the end. It leaves about 0.08 seconds after the last sound, subject to the minimum length.
Every 10 ms, the node removes the DC offset for measurement and uses the louder channel’s RMS level. To count as silence, the level must be at or below −70 dBFS and at least 45 dB below the passage’s 90th-percentile level.
This allows faint noise or dither in the tail while protecting soft endings in quiet recordings.
The start time (`voice_start`), pauses between phrases, and style passages stay unchanged.

## Style mode

- **turn** uses the clip as a previous example. Try this first with vocals.
- **slot** includes the clip in the current prompt.
- **both** uses both methods for the style clip.

## Output

- `duration` sets the maximum length in seconds.
- Keep `seed` fixed to compare references.

With vocals, the node reads the tempo, key, and meter numerator from the generated ABC header through the first `K:` line.
The node ignores changes later in the score, missing or unrecognized fields, and tempos that are nonfinite or round to zero.

With a voice reference, a stop token in the first second of new music triggers up to five retries.
Each retry increments only the music seed by one.
If all six attempts stop early, choose a seed at least 6 away from the original or select a different vocal passage.
Changing the seed by just 1 reuses five of the six music seeds.

1. Connect **song** to **samples** on **VAE Decode Audio**.
2. Connect the same checkpoint’s `VAE` to the decoder.
3. Send `AUDIO` to **Save Audio (Advanced)**.

The saved song starts after the reference clip.

## Check the reference ranges

Connect `reference_ranges` to **Preview as Text**.

Each line shows the start and end in seconds from the beginning of the source file.

The node aligns the passage length to 0.08-second increments and excludes any silence it adds.

To check an automatic selection before generation:

1. Leave `voice_lyrics` blank with `voice_audio` connected.
2. Run once and check the `voice` range in the error message.
3. Transcribe that range and run again.
