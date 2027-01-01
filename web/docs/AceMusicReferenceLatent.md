Build a masked audio latent for the standard **KSampler**.

1. Connect **conditioning** directly from **ACE Music Flash Generate Music** using the reference CLIP.
2. Send that same conditioning to KSampler **positive** and **negative** with **CFG 1**.
3. Connect this node’s **LATENT** to KSampler **latent_image**. Use the checkpoint MODEL.
4. For the original settings, match the Generate Music seed and select **15 steps**, **ab3**, **simple**, **denoise 1**.
5. Send the result to **ACE Music Flash Trim Reference**.

The actual music codes determine the length. Generate Music’s **seconds** already includes the reference and silence. Leave it unconnected. Skip Empty Latent Audio.

The noise mask protects the reference. With both inputs, the voice occupies the beginning and the style goes into the prompt. Use a single conditioning from the same branch.
