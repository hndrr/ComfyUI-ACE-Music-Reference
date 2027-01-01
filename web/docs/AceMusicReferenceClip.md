Use a vocal stem, a style recording or both with the official ACE Music Flash nodes.

## Connect

1. Send CLIP and VAE from the same ACE Music v1 Flash checkpoint to this node.
2. Connect **Load Audio** to `voice_audio` for isolated singing or `style_audio` for a backing track or full mix. Disconnect any unused input.
3. Send **clip** to **ACE Music Flash Generate Music**. Enter the new caption, lyrics, duration and seed there. Use the original checkpoint CLIP for an independent song without references.
4. Send **reference_ranges** to **Preview as Text** to see the source times in seconds.

## Choose the passages

For each input set start and end in seconds, for example 1 and 9. Pick **3–20 seconds**. Use `-1` for both to select automatically, or only for the end to find a stop after your chosen start. The displayed ranges follow the actual 0.08-second alignment and exclude the separator.

With vocals, put only the words sung in the selected passage in **voice_lyrics**. To find the times first, leave it blank and run once. The error shows the selected passage. Fill in the transcript and the new lyrics before generating.

## Style and score

- **slot** inserts the style in the current prompt.
- **turn** adds a previous example. Try this when using both recordings.
- **both** applies both methods to the same style recording.

To match the original node, turn **generate missing ABC** on for voice and off for style alone. For separate scoring, connect the same CLIP to **ACE Music Flash Generate ABC**. Use the same song settings and connect its ABC and plan to Generate Music under **use supplied plan**.

Send Generate Music conditioning to **ACE Music Flash Reference Latent** and KSampler.
