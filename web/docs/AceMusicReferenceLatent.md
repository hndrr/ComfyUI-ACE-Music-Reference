Build a masked [ACE Music](https://acemusic.ai) audio latent for the standard **KSampler**.

## Connect

1. Connect **conditioning** directly from **ACE Music Flash Generate Music** using the reference `CLIP`.
2. Send that same conditioning to KSampler **positive** and **negative** with **CFG 1**.
3. Connect this node’s **LATENT** to KSampler **latent_image**. Use the checkpoint `MODEL`.
4. To match the all-in-one **Voice & Style Reference** node, use the same seed as Generate Music and select **15 steps**, **ab3**, **simple**, **denoise 1**.
5. Send the result to **ACE Music Flash Trim Reference**.

## Notes

- The actual music codes determine the length.
- Generate Music’s **seconds** already includes the reference and silence. Leave it unconnected.
- Skip **Empty Latent Audio**.
- The noise mask protects the reference. With both inputs, the voice occupies the beginning and the style goes into the prompt.
- Use a single conditioning from the same branch.

## Two wiring mistakes can go undetected

- Decoding without **Trim Reference** leaves the reference and silence at the start of the song.
- Feeding **KSampler** `CONDITIONING` from another branch or the original `CLIP` can generate the song from the wrong, possibly truncated music codes.
