Keep only the new [ACE Music](https://acemusic.ai) song after sampling.

## Connect

1. Connect **samples** from the standard **KSampler** that used **ACE Music Flash Reference Latent**.
2. Send **song** to **VAE Decode Audio** with the checkpoint `VAE`, then to **Save Audio (Advanced)**.

## Notes

- This removes the exact reference and separator frames, drops the noise mask, and restores the audio timing for decoding.
- No duration input is needed.
- If the length information is missing or the sample length changed, connect **KSampler** directly and check the upstream reference latent.

## Two wiring mistakes can go undetected

- Decoding without **Trim Reference** leaves the reference and silence at the start of the song.
- Feeding **KSampler** `CONDITIONING` from another branch or the original `CLIP` can generate the song from the wrong, possibly truncated music codes.
