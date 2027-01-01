Keep only the new song after sampling.

1. Connect **samples** from the standard **KSampler** that used **ACE Music Flash Reference Latent**.
2. Send **song** to **VAE Decode Audio** with the checkpoint VAE, then to **Save Audio (Advanced)**.

This removes the exact reference and separator frames, drops the noise mask and restores the audio timing for decoding. No duration input is needed. If the length information is missing or the sample length changed, connect KSampler directly and check the upstream reference latent.
