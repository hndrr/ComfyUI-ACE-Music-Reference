"""ACE Music v1 Flash voice and style references with native ComfyUI weights."""
import logging

from .passage import SAMPLES_PER_FRAME, select
from .reference import INCOMPATIBLE, MAX_SONG_FRAMES, PREFIX, attach, check_clip, has_words, prompt_lyrics


def _prepare_reference(clip, vae, voice_lyrics, voice_start, voice_end, style_start, style_end, style_mode,
                       voice_audio, style_audio, *, song=None):
    if voice_audio is None and style_audio is None:
        raise ValueError("Connect voice_audio, style_audio, or both")
    voice_lyrics = voice_lyrics.strip()
    clips = {}
    ranges = []
    for kind, audio, start, end, words in (
        ("voice", voice_audio, voice_start, voice_end, voice_lyrics),
        ("style", style_audio, style_start, style_end, ""),
    ):
        if audio is not None:
            wave, first, last = select(audio, kind, start, end)
            clips[kind] = (wave, words)
            ranges.append(f"{kind}: {first:.2f}–{last:.2f} s")
    reference_ranges = "\n".join(ranges)
    logging.info("ACE Music reference ranges:\n%s", reference_ranges)

    words = voice_lyrics if voice_audio is not None else None
    if song is not None:
        # Saved workflows have the whole prompt available before loading weights.
        prompt_lyrics(*song, words, reference_ranges)
    elif words is not None and not has_words(words):
        raise ValueError(f"Provide voice_lyrics for the selected voice range.\n{reference_ranges}")
    if style_mode not in ("slot", "turn", "both"):
        raise ValueError("Choose slot, turn or both for style_mode")
    music_start = check_clip(clip)
    from .tokenizer import encode_references

    refs = encode_references(clip, vae, clips)
    if refs.keys() != clips.keys():
        raise RuntimeError(f"{INCOMPATIBLE} Missing encoded reference.")
    for kind, (_, codes) in refs.items():
        logging.info("ACE Music %s reference: %d frames, %d distinct codes", kind, len(codes), codes.unique().numel())
    return attach(clip, refs, words, style_mode, reference_ranges, music_start), reference_ranges


class AceMusicReferenceClip:
    CATEGORY = "model/conditioning/ace"
    FUNCTION = "prepare"
    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "reference_ranges")
    DESCRIPTION = (
        "Connect this ACE Music (https://acemusic.ai) CLIP to Generate Music or Generate ABC. "
        "The original CLIP remains available for other songs. "
        "ACE Music v1 Flash prohibits imitating an identifiable singer’s or artist’s voice, name or likeness "
        "without prior consent from the artist, a parent or guardian for minors, or the rights holder for "
        "deceased artists. Do not present generated content as a real person’s work or performance if they "
        "did not make it."
    )

    @classmethod
    def INPUT_TYPES(cls):
        start = ("FLOAT", {"default": -1.0, "min": -1.0, "step": 0.01,
                           "tooltip": "Start in seconds. -1 selects a passage automatically."})
        end = ("FLOAT", {"default": -1.0, "min": -1.0, "step": 0.01,
                         "tooltip": "End in seconds. -1 uses an automatic end. Specify both for a 3–20 s clip."})
        return {
            "required": {
                "clip": ("CLIP",), "vae": ("VAE",),
                "voice_lyrics": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Words sung in the selected vocal passage only."}),
                "voice_start": start, "voice_end": end, "style_start": start, "style_end": end,
                "style_mode": (["slot", "turn", "both"],),
            },
            "optional": {
                "voice_audio": ("AUDIO", {"tooltip": "Isolated singing voice."}),
                "style_audio": ("AUDIO", {"tooltip": "Full mix or instrumental."}),
            },
        }

    def prepare(self, clip, vae, voice_lyrics, voice_start, voice_end, style_start, style_end, style_mode,
                voice_audio=None, style_audio=None):
        return _prepare_reference(clip, vae, voice_lyrics, voice_start, voice_end, style_start, style_end,
                                  style_mode, voice_audio, style_audio)


class AceMusicReferenceLatent:
    CATEGORY = "model/latent/ace"
    FUNCTION = "prepare"
    RETURN_TYPES = ("LATENT",)
    DESCRIPTION = ("Connect conditioning from ACE Music (https://acemusic.ai) Generate Music. The reference is protected by a noise mask. "
                   "Connect this latent to KSampler.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",)}}

    def prepare(self, conditioning):
        import torch

        if len(conditioning) != 1 or PREFIX not in conditioning[0][1]:
            raise ValueError("Use one Generate Music conditioning made with ACE Music Flash Reference CLIP")
        extra = conditioning[0][1]
        prefix, codes = extra[PREFIX], extra.get("audio_codes")
        n = len(prefix)
        if (codes is None or codes.ndim != 2 or codes.shape[0] != 1 or prefix.shape != (n, 128)
                or n <= 0 or not 0 < codes.shape[1] - n <= MAX_SONG_FRAMES):
            raise ValueError(f"{INCOMPATIBLE} Invalid reference or audio_codes length.")
        frames = codes.shape[1]
        latent = torch.zeros(1, 128, frames)
        latent[0, :, :n] = prefix.T
        mask = torch.ones(1, 1, frames)
        mask[..., :n] = 0
        return ({"samples": latent, "type": "audio", "downscale_ratio_temporal": SAMPLES_PER_FRAME,
                 "noise_mask": mask, PREFIX: (n, frames)},)


class AceMusicReferenceTrim:
    CATEGORY = "model/latent/ace"
    FUNCTION = "trim"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("song",)
    DESCRIPTION = "Remove the ACE Music (https://acemusic.ai) reference and separator after KSampler. Connect song to VAE Decode Audio."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    def trim(self, samples):
        if PREFIX not in samples:
            raise ValueError("Expected KSampler output from ACE Music Flash Reference Latent. Missing trim lengths.")
        n, frames = samples[PREFIX]
        x = samples["samples"]
        mask = samples.get("noise_mask")
        if (x.shape != (1, 128, frames) or n <= 0 or not 0 < frames - n <= MAX_SONG_FRAMES
                or mask is None or mask.shape != (1, 1, frames)
                or mask[..., :n].any() or not (mask[..., n:] == 1).all()):
            raise ValueError("The sampled latent or mask no longer matches the ACE Music reference length")
        return ({"samples": x[..., n:].contiguous(), "type": "audio", "downscale_ratio_temporal": SAMPLES_PER_FRAME},)


class AceMusicReference:
    CATEGORY = "model/conditioning/ace"
    FUNCTION = "generate"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("song", "reference_ranges")
    DESCRIPTION = ("Use ACE Music (https://acemusic.ai) with a vocal stem, a full mix for style, or both. "
                   "Send song to VAE Decode Audio and reference_ranges to Preview as Text.")

    @classmethod
    def INPUT_TYPES(cls):
        schema = AceMusicReferenceClip.INPUT_TYPES()
        schema["required"] = {
            "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
            "caption": ("STRING", {"multiline": True}),
            "lyrics": ("STRING", {"multiline": True, "tooltip": "Lyrics of the new song."}),
            "duration": ("INT", {"default": 30, "min": 1, "max": 600}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            **schema["required"],
        }
        return schema

    def generate(self, model, clip, vae, caption, lyrics, duration, seed, voice_lyrics, voice_start,
                 voice_end, style_start, style_end, style_mode, voice_audio=None, style_audio=None):
        if voice_audio is None and style_audio is None:
            raise ValueError("Connect voice_audio, style_audio, or both")
        if not caption.strip():
            raise ValueError("Describe the new song in caption")
        reference, ranges = _prepare_reference(
            clip, vae, voice_lyrics, voice_start, voice_end, style_start, style_end, style_mode, voice_audio, style_audio,
            song=(caption, lyrics))

        from comfy_extras.nodes_ace import TextEncodeAceMusicFlash
        from nodes import KSampler

        conditioning, _ = TextEncodeAceMusicFlash.execute(reference, caption, lyrics, duration, seed,
                                                         use_abc=voice_audio is not None)
        latent, = AceMusicReferenceLatent().prepare(conditioning)
        sampled, = KSampler().sample(model, seed, 15, 1.0, "ab3", "simple", conditioning, [], latent)
        song, = AceMusicReferenceTrim().trim(sampled)
        return song, ranges
