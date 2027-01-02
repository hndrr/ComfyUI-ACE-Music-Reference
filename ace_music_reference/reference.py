# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see ../LICENSES/Apache-2.0.txt):
# acemusic/lm/contract.py (add_style, replace_cot_field), acemusic/reference.py (voice_lyrics),
# acemusic/options.py (score_metas) and acemusic/lm/stages.py (plan_following_score, voice retries).
# Add the reference to ComfyUI's Flash chat and music prefix on a private CLIP.
"""Bridge the missing reference inputs of ComfyUI's Flash encoder."""
import copy
import inspect
import logging
import math
import re

import yaml

from .passage import FRAME_RATE

MAX_SONG_FRAMES = 600 * FRAME_RATE
VOICE_RETRIES = 5
PREFIX = "ace_music_reference"
INCOMPATIBLE = "Incompatible ACE Music Flash API. Check the ComfyUI version (tested with v0.50.0)."


def private_view(model):
    """Shadow methods on a separate instance without copying the weights."""
    view = copy.copy(model)
    if view is model:
        raise RuntimeError(f"{INCOMPATIBLE} Expected a separate model view.")
    return view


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
        # Bind the actual positional calls. Parameter names and extra optional
        # arguments may change without breaking this integration.
        for method, count in ((encoder._plan, 1), (encoder._abc, 4), (encoder._run_stage, 6),
                              (encoder.lm.generate_stage, 9), (encoder.lm.step, 5),
                              (encoder.encode_token_weights, 1)):
            inspect.signature(method).bind(*([None] * count))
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


def score_metas(abc):
    """Read ABC headers in the units and spelling used by the Flash plan."""
    # The first K: ends the tune header, even when its mode is unsupported.
    # If K: is missing, stop at the first line of music.
    header = []
    for line in abc.splitlines():
        if not line.strip() or line.startswith("%"):
            continue
        if not re.match(r"[A-Za-z+]:", line):
            break
        header.append(line)
        if line.startswith("K:"):
            break
    abc = "\n".join(header)
    metas = {}
    key = re.search(r"^K:[ \t]*([A-G])([#b]?)[ \t]*(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:[ \t]*([1-9]\d*)/[1-9]\d*\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:[ \t]*(?:([1-9]\d*)/([1-9]\d*)[ \t]*=[ \t]*)?(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        try:
            bpm = float(tempo[3]) * (4 * int(tempo[1]) / int(tempo[2]) if tempo[1] else 1)
        except (OverflowError, ValueError):
            return metas  # The note value cannot be represented.
        bpm = int(bpm) if bpm.is_integer() else round(bpm, 1)
        if math.isfinite(bpm) and bpm > 0:
            metas["bpm"] = bpm
    return metas


def block_plan(plan):
    # Flash inserts a top-level duration line. A flow mapping must be expanded
    # before that edit, or the new field would fall outside the closing brace.
    body = plan.strip().removeprefix("<think>").removesuffix("</think>").strip()
    try:
        node = yaml.compose(body, Loader=yaml.SafeLoader)
        if not isinstance(node, yaml.MappingNode) or not node.flow_style:
            return plan
        fields = yaml.safe_load(body)
        return yaml.safe_dump(fields, sort_keys=False, allow_unicode=True) if fields else "<think></think>"
    except yaml.YAMLError:
        return plan  # Let Flash replace duration before validating the supplied text.


def replace_cot_field(body, key, value):
    # Use YAML spans so a wrapped caption, even one containing "bpm:", stays intact.
    node = yaml.compose(body, Loader=yaml.SafeLoader)
    matches = [(k, v) for k, v in node.value if k.value == key]
    if len(matches) > 1 or node.flow_style:
        # ComfyUI accepts duplicates with the last value winning. Rebuild the
        # mapping when a single field edit would leave conflicting values.
        fields = yaml.safe_load(body)
        fields[key] = value
        return yaml.safe_dump(fields, sort_keys=False, allow_unicode=True).rstrip("\n")
    if not matches:
        return body + f"\n{key}: {value}"
    name, field = matches[0]
    begin, finish = name.start_mark.index, field.end_mark.index
    line_break = "\n" if body[begin:finish].endswith("\n") else ""
    return body[:begin] + f"{key}: {value}{line_break}" + body[finish:]


def plan_following_score(plan, score, supplied, meta=None):
    """Keep the music prefix and DiT metadata in sync, respecting supplied fields."""
    # Parse exactly the text accepted by Flash, including plans without an opening tag.
    body = plan.removeprefix("<think>").removesuffix("</think>").strip()
    if meta is None:
        meta = yaml.safe_load(body)
    if not isinstance(meta, dict):
        return plan, meta
    given = {k for k, v in meta.items() if v not in (None, "", "N/A")} if supplied.strip() else set()
    changes = {k: v for k, v in score_metas(score).items() if k not in given and str(meta.get(k)) != str(v)}
    if not changes:
        return plan, meta
    updated = body
    try:
        for key, value in changes.items():
            updated = replace_cot_field(updated, key, value)
        parsed = yaml.safe_load(updated)
    except yaml.YAMLError:
        # A span edit can invalidate an anchor or a document boundary. Keep
        # both consumers on the plan that already passed Flash's validation.
        return plan, meta
    if not isinstance(parsed, dict) or any(str(parsed.get(k)) != str(v) for k, v in changes.items()):
        return plan, meta
    return plan.replace(body, updated, 1), meta | changes


def attach(clip, refs, voice_lyrics, style_mode, ranges, music_start):
    import torch

    # CLIP.clone() shares both objects. Copy their method views, never the weights.
    result = clip.clone()
    if result is clip:
        raise RuntimeError(f"{INCOMPATIBLE} Expected a separate CLIP clone.")
    result.tokenizer = private_view(clip.tokenizer)
    original = clip.cond_stage_model
    encoder = result.cond_stage_model = private_view(original)
    setattr(encoder, PREFIX, True)
    prefix, codes = refs.get("voice") or refs["style"]
    for latent, ids in refs.values():
        if ids.ndim != 1 or latent.shape != (len(ids), 128) or len(ids) == 0:
            raise ValueError("ACE reference latent and music token lengths must match")
    n = len(codes)
    tokenize = clip.tokenizer.tokenize_with_weights
    encode = encoder.encode_token_weights
    generate = encoder.generate

    def with_reference(text, return_word_ids=False, lyrics="", duration=30.0, **kwargs):
        words = prompt_lyrics(text, lyrics, voice_lyrics, ranges)
        tokens = tokenize(text, return_word_ids, lyrics=words, duration=duration, **kwargs)
        required = {"chat", "lyrics", "duration", "tokenizer", "sampling", "loop_depth", "plan", "abc", "use_abc"}
        if not isinstance(tokens, dict) or not required <= tokens.keys() or not isinstance(tokens["chat"], str):
            raise RuntimeError(f"{INCOMPATIBLE} Unexpected tokenizer result.")
        if tokens["plan"]:
            tokens["plan"] = block_plan(tokens["plan"])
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

            def continue_voice(ids, limit, stage, seed, device, dtype, *options, **kwargs):
                tokens["ace_voice_used"] = True
                prompt = ids + voice_ids
                # FlashLM omits the stop reason. Only a stop token can end generation
                # before both the requested length and the end of the position table.
                available = encoder.lm.initial_state.num_embeddings - len(prompt)
                minimum = min(FRAME_RATE, limit, available)
                for retry in range(VOICE_RETRIES + 1):
                    if retry:
                        logging.info("ACE Music stopped after the voice clip. Retrying music tokens (%d/%d).",
                                     retry, VOICE_RETRIES)
                    song = encoder.lm.generate_stage(prompt, limit, stage, (seed + retry) % (2**64), device,
                                                     torch.bfloat16, *options, **kwargs)
                    if len(song) >= minimum:
                        return song
                raise RuntimeError(
                    f"ACE Music stopped right after the voice clip with {VOICE_RETRIES + 1} consecutive seeds. "
                    f"Try a seed at least {VOICE_RETRIES + 1} away to avoid overlap, "
                    "or select a different voice passage."
                )

            # Let the installed _run_stage encode the text and choose seed and
            # sampling options. Scope the LM override to this request only.
            music = private_view(original)
            music.execution_device = encoder.execution_device
            lm = private_view(encoder.lm)
            lm.generate_stage = continue_voice
            object.__setattr__(music, "lm", lm)  # Do not edit the shared nn.Module registry.
            return music._run_stage(tokens, prefix, stage, limit, seed, sampling)

        encoder._plan = with_duration
        encoder._run_stage = with_voice

    def generate_abc(tokens, *args, **kwargs):
        # Leave the token limit, sampling and incomplete-bar handling to Generate ABC.
        ids = generate(tokens, *args, **kwargs)
        if not tokens["use_abc"]:
            return ids
        codec = tokens["tokenizer"].lm
        text = codec.decode(ids, skip_special_tokens=False)
        # Match Generate ABC's full boundary so a caption can contain an <abc> line.
        body, boundary, score = text.partition("</think>\n<abc>\n")
        if not boundary:
            return ids
        plan = body + "</think>"
        followed, _ = plan_following_score(plan, score.removesuffix("</abc>"), tokens["plan"])
        if followed == plan:
            return ids
        return codec.encode(followed + "\n<abc>\n" + score, add_special_tokens=False).ids

    encoder.generate = generate_abc

    def encode_with_score(tokens):
        # Flash builds its music prefix immediately after _plan. Resolve both stages
        # first, then let a request-local view reuse them, even for an empty score.
        text, meta = encoder._plan(tokens)
        score = tokens["abc"]
        if not score.strip():
            score = encoder._abc(tokens, text, 8192)
        followed = plan_following_score(text, score, tokens["plan"], meta)
        music = private_view(original)
        music.execution_device = encoder.execution_device
        music._run_stage = encoder._run_stage
        music._plan = lambda _: followed
        music._abc = lambda *_: score
        return music.encode_token_weights(tokens)

    def with_codes(tokens):
        request = tokens.copy()
        if request.pop(PREFIX, None) is not prefix:
            raise RuntimeError(f"{INCOMPATIBLE} Missing reference prompt.")
        encoded = encode_with_score(request) if request["use_abc"] else encode(request)
        if len(encoded) != 3 or not isinstance(encoded[2], dict):
            raise RuntimeError(f"{INCOMPATIBLE} Expected Flash conditioning and audio_codes.")
        cond, pooled, extra = encoded
        if "voice" in refs and not request.get("ace_voice_used"):
            raise RuntimeError(f"{INCOMPATIBLE} Flash skipped the voice prefix.")
        song = extra.get("audio_codes")
        if song is None or song.ndim != 2 or song.shape[0] != 1 or not 0 < song.shape[1] <= MAX_SONG_FRAMES:
            raise RuntimeError(f"{INCOMPATIBLE} Invalid audio_codes or song duration over 600 seconds.")
        # Generate Music computes seconds from these codes. Keep the matching
        # reference in the same conditioning so two cached branches cannot mix.
        return cond, pooled, {**extra, "audio_codes": torch.cat((codes[None], song), dim=1), PREFIX: prefix}

    encoder.encode_token_weights = with_codes
    return result
