# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see LICENSE):
# acemusic/lm/contract.py (add_style) and acemusic/reference.py (voice_lyrics).
# Add the reference to ComfyUI's Flash chat and music prefix on a private CLIP.
"""Bridge the missing reference inputs of ComfyUI's Flash encoder."""
import copy
import inspect
import math
import re

from .passage import FRAME_RATE

MAX_FRAMES = 600 * FRAME_RATE
PREFIX = "ace_music_reference"
INCOMPATIBLE = "Incompatible ACE Music Flash API. Check the ComfyUI version (tested with v0.50.0)."


def check_clip(clip):
    try:
        from comfy.text_encoders.ace_music_flash import AceMusicFlashTextEncoder, FRAMES_PER_SECOND, MUSIC_START
    except ImportError as exc:
        raise RuntimeError(INCOMPATIBLE) from exc
    encoder = getattr(clip, "cond_stage_model", None)
    if not isinstance(encoder, AceMusicFlashTextEncoder):
        raise ValueError("Use the CLIP from the ACE Music v1 Flash checkpoint")
    if getattr(encoder, PREFIX, False):
        raise ValueError("Connect the original checkpoint CLIP. Set both references on one node.")
    if FRAMES_PER_SECOND != FRAME_RATE:
        raise RuntimeError(INCOMPATIBLE)
    try:
        if not callable(clip.tokenizer.tokenize_with_weights) or not callable(encoder.generate):
            raise RuntimeError(INCOMPATIBLE)
        for method, names in (
            (encoder._plan, ("tokens",)),
            (encoder._run_stage, ("tokens", "prefix", "stage", "limit", "seed", "sampling")),
            (encoder.lm.generate_stage, ("prefix", "limit", "stage", "seed", "device", "dtype",
                                         "tokenizer", "sampling", "loop_depth")),
            (encoder.encode_token_weights, ("tokens",)),
        ):
            if tuple(inspect.signature(method).parameters) != names:
                raise RuntimeError(f"{INCOMPATIBLE} Unexpected signature of {method.__name__}.")
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(INCOMPATIBLE) from exc
    return MUSIC_START


def has_words(text):
    return bool(re.sub(r"\[[^\]]*\]", "", text).strip())


def prompt_lyrics(caption, lyrics, voice_lyrics, ranges):
    if not caption.strip():
        raise ValueError("Describe the new song in caption")
    if voice_lyrics is not None:
        if not has_words(voice_lyrics) or not has_words(lyrics):
            raise ValueError(
                f"Provide voice_lyrics for the selected voice range and lyrics for the new song.\n{ranges}"
            )
        heading = "" if voice_lyrics.startswith("[") else "[Verse]\n"
        lyrics = f"{heading}{voice_lyrics}\n\n{lyrics}"
    if len(f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n") > 4096:
        raise ValueError("Shorten the caption or lyrics to fit the 4096-character prompt")
    return lyrics


def style_prompt(tokenize, chat, codes, mode):
    marker = "\n\n# Reference\nnone\nuse_abc: "
    user = "<|im_start|>user\n"
    head, found, tail = chat.rpartition(marker)
    if not found or user not in head:
        raise RuntimeError(f"{INCOMPATIBLE} Unexpected reference prompt format.")
    music = "".join(f"<|{code:05d}|>" for code in codes.tolist())
    if mode in ("slot", "both"):
        chat = head + marker.replace("none", music) + tail
    if mode in ("turn", "both"):
        prior = tokenize("A song", lyrics="", use_abc=False)["chat"]
        plan = f"<think>\ncaption: A song\nduration: {round(len(codes) / FRAME_RATE)}\n</think>"
        chat = prior + plan + "\n\n" + music + "<|im_end|>\n" + user + chat.split(user, 1)[1]
    return chat


def attach(clip, refs, voice_lyrics, style_mode, ranges, music_start):
    import torch

    # CLIP.clone() shares both objects. Copy their method views, never the weights.
    result = clip.clone()
    if result is clip:
        raise RuntimeError(f"{INCOMPATIBLE} Expected a separate CLIP clone.")
    result.tokenizer = copy.copy(clip.tokenizer)
    encoder = result.cond_stage_model = copy.copy(clip.cond_stage_model)
    setattr(encoder, PREFIX, True)
    prefix, codes = refs.get("voice") or refs["style"]
    for latent, ids in refs.values():
        if ids.ndim != 1 or latent.shape != (len(ids), 128) or not 0 < len(ids) < MAX_FRAMES:
            raise ValueError("ACE reference latent and music token lengths must match")
    n = len(codes)
    tokenize = clip.tokenizer.tokenize_with_weights
    encode = encoder.encode_token_weights

    def with_reference(text, return_word_ids=False, lyrics="", duration=30.0, **kwargs):
        words = prompt_lyrics(text, lyrics, voice_lyrics, ranges)
        # Flash floors seconds * 25. Some frame-aligned caps (e.g. 14898 / 25)
        # round down by one frame on the way back to an integer.
        cap = (MAX_FRAMES - n) / FRAME_RATE
        if duration >= cap:
            duration = math.nextafter(cap, math.inf) if cap * FRAME_RATE < MAX_FRAMES - n else cap
        tokens = tokenize(text, return_word_ids, lyrics=words, duration=duration, **kwargs)
        required = {"chat", "lyrics", "duration", "tokenizer", "sampling", "loop_depth"}
        if not isinstance(tokens, dict) or not required <= tokens.keys() or not isinstance(tokens["chat"], str):
            raise RuntimeError(f"{INCOMPATIBLE} Unexpected tokenizer result.")
        tokens["lyrics"] = lyrics  # Only the LM sees the transcript. The DiT sings the new words.
        if "style" in refs:
            tokens["chat"] = style_prompt(tokenize, tokens["chat"], refs["style"][1], style_mode)
        tokens[PREFIX] = prefix
        return tokens

    result.tokenizer.tokenize_with_weights = with_reference
    if "voice" in refs:
        plan = encoder._plan
        run_stage = encoder._run_stage
        voice_ids = (codes + music_start).tolist()

        def with_duration(tokens):
            # Plan for the entire continuation. Keep the DiT and music limit on the new song.
            return plan(dict(tokens, duration=min(600, tokens["duration"] + n / FRAME_RATE)))

        def with_voice(tokens, prefix, stage, limit, seed, sampling=None):
            if stage != "music":
                return run_stage(tokens, prefix, stage, limit, seed, sampling)
            # _run_stage only accepts text. Append raw music IDs and keep the
            # original voice path's bfloat16 precision, including on CPU.
            tokenizer = tokens["tokenizer"].lm
            ids = tokenizer.encode(prefix, add_special_tokens=False).ids + voice_ids
            tokens["ace_voice_used"] = True
            return encoder.lm.generate_stage(ids, limit, stage, seed % (2 ** 64), encoder.execution_device,
                                             torch.bfloat16, tokenizer, sampling or tokens["sampling"].get(stage),
                                             tokens["loop_depth"])

        encoder._plan = with_duration
        encoder._run_stage = with_voice

    def with_codes(tokens):
        request = tokens.copy()
        if request.pop(PREFIX, None) is not prefix:
            raise RuntimeError(f"{INCOMPATIBLE} Missing reference prompt.")
        encoded = encode(request)
        if len(encoded) != 3 or not isinstance(encoded[2], dict):
            raise RuntimeError(f"{INCOMPATIBLE} Expected Flash conditioning and audio_codes.")
        cond, pooled, extra = encoded
        if "voice" in refs and not request.get("ace_voice_used"):
            raise RuntimeError(f"{INCOMPATIBLE} Flash skipped the voice prefix.")
        song = extra.get("audio_codes")
        if song is None or song.ndim != 2 or song.shape[0] != 1 or not 0 < song.shape[1] <= MAX_FRAMES - n:
            raise RuntimeError(f"{INCOMPATIBLE} Invalid audio_codes or total duration over 600 seconds.")
        # Generate Music computes seconds from these codes. Keep the matching
        # reference in the same conditioning so two cached branches cannot mix.
        return cond, pooled, {**extra, "audio_codes": torch.cat((codes[None], song), dim=1), PREFIX: prefix}

    encoder.encode_token_weights = with_codes
    return result
