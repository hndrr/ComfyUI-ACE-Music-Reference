# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see ../LICENSES/Apache-2.0.txt):
# acemusic/backend/pytorch/audio_tokenizer.py, acemusic/lm/audio_prompt.py and
# acemusic/backend/song_encoder.py. Run the projector, prompt and level adjustment
# on ComfyUI's CLIP with temporary bypass adapters for the tokenizer LoRA.
#
# ACE Music follows the prompt format of HoppouAI's LM Audio Tokenizer (flash_tokenize.py).
# This node handles a single window per clip. See ../LICENSES/LM-Audio-Tokenizer/NOTICE.
#
# Call the installed ComfyUI FlashLM.step API for the shared layers.
"""Turn a short vocal or style recording into ACE Flash music tokens on ComfyUI's CLIP."""
from pathlib import Path

import torch
from torch.nn import functional as F

import comfy.model_management as mm
import comfy.model_prefetch as prefetch
from comfy.text_encoders.ace_music_flash import INSTRUCTION, MUSIC_START, VOCAB
from comfy.utils import load_torch_file
from comfy.weight_adapter import BypassInjectionManager
from comfy.weight_adapter.lora import LoRAAdapter
import folder_paths

from .ms2 import LatentEncoder


class _TokenizerLoRA(LoRAAdapter):
    def h(self, x, base_out):
        delta = super().h(x, base_out)
        self.applied = True
        return delta


def _require_lora(clip):
    if not clip.patcher.is_injected:
        raise RuntimeError("ACE audio tokenizer LoRA is not active. Free memory and retry reference encoding.")


def _invalidate_combined_weights(manager):
    # ComfyUI checks comfy_force_forward only when building a CombinedLinear.
    # Make prefetch reload the whole group on each change of hooks. Its members
    # share storage, so clearing the combined tensor alone would lose their weights.
    groups = {getattr(hook.module, "_combined_linear", None) for hook in manager.hooks}
    groups.discard(None)
    for group in groups:
        for layer in group.linears:
            if hasattr(layer, "_v_signature"):
                layer._v_signature = None


def encode_references(clip, vae, clips):
    root = Path(folder_paths.models_dir) / "ace_music_v1_flash" / "audio-encoder"
    ms2_path = root / "ms2/ms2_latent_encoder.safetensors"
    lora_path = root / "tokenizer/flash-audiotok-lm-lora.safetensors"
    projector_path = root / "tokenizer/flash-audiotok-lm-projector.safetensors"
    missing = [str(path) for path in (ms2_path, lora_path, projector_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Place the missing ACE Music reference weights at:\n" + "\n".join(missing))

    state = load_torch_file(str(ms2_path))
    net = LatentEncoder(state["subspace"].shape[1])
    net.load_state_dict(state)
    net.eval().to(vae.device)
    mm.load_models_gpu([vae.patcher], force_full_load=True)
    object.__setattr__(net, "decoder", vae.first_stage_model)
    latents = {}
    for kind, (wave, _) in clips.items():
        mm.throw_exception_if_processing_interrupted()
        # Preserve the original level in the DiT prefix. Only the tokenizer uses -13 dBFS.
        latents[kind] = (net.encode(wave).cpu(), net.encode(wave * (10 ** (-13 / 20) / wave.square().mean().sqrt())))
    del net, state

    # Keep the checkpoint's ConvRot INT8 weights intact. Bypass adapters add the
    # low-rank response after each linear operation during tokenization only.
    adapted = clip.clone()
    if adapted is clip or adapted.patcher is clip.patcher:
        raise RuntimeError("Incompatible ComfyUI CLIP clone: expected a separate tokenizer LoRA patcher")
    manager = BypassInjectionManager()
    adapters = []
    weights = load_torch_file(str(lora_path))
    for key, down in weights.items():
        if key.endswith("/A"):
            up = weights[key[:-1] + "B"]
            adapter = _TokenizerLoRA(set(), (up, down, 64, None, None, None))
            adapters.append(adapter)
            manager.add_adapter("lm.layers." + key[:-2].replace("/", "."), adapter)
    injections = manager.create_injections(adapted.cond_stage_model)
    if manager.get_hook_count() != 150 or len(weights) != 300:
        raise ValueError("Incompatible ACE Music Flash tokenizer LoRA or CLIP")
    adapted.patcher.set_injections("ace_audio_tokenizer", injections)
    device = adapted.patcher.load_device
    state = load_torch_file(str(projector_path))
    projector = {key: value.to(device=device, dtype=torch.float32) for key, value in state.items()}
    result = {}
    try:
        adapted.load_model()
        _require_lora(adapted)
        _invalidate_combined_weights(manager)
        for kind, (latent, leveled) in latents.items():
            # A combined projection can skip injected hooks. Shared layers run
            # twice, so count distinct adapters separately for each reference.
            for adapter in adapters:
                adapter.applied = False
            tokens = tokenize(adapted, projector, leveled.to(device), clips[kind][1])
            _require_lora(adapted)
            applied = sum(adapter.applied for adapter in adapters)
            if applied != len(adapters):
                raise RuntimeError(
                    f"ACE audio tokenizer ran {applied} of {len(adapters)} LoRA adapters for the {kind} reference. "
                    "Check the ComfyUI version."
                )
            result[kind] = (latent, tokens)
    finally:
        # The clone shares CLIP's layers. A partial injection leaves is_injected false.
        for injection in injections:
            injection.eject(adapted.patcher)
        _invalidate_combined_weights(manager)
        clip.load_model()
    return result


def _audio_rows(clip, embeddings, frames):
    """Run a single Flash prefill on projected audio, retaining all answer rows."""
    from contextlib import ExitStack

    from comfy.model_state import ModelState
    from comfy.text_encoders.llama import KVCacheModel, rope_matrix
    from comfy.text_encoders.qwen35 import Qwen35

    from .reference import private_view

    lm = clip.cond_stage_model.lm
    device, dtype = embeddings.device, embeddings.dtype
    length = embeddings.shape[1]
    if length > lm.initial_state.num_embeddings:
        raise ValueError("ACE reference exceeds the Flash position table. Shorten the vocal transcript.")
    if len(lm.layers) != 24:
        raise RuntimeError("Incompatible Flash audio tokenizer: expected 24 physical layers")

    # ACE Music's audio tokenizer uses two passes through its middle eight layers.
    # See acemusic/backend/pytorch/lm_transformers.py (logical_layout).
    layers = list(lm.layers)
    layers[16:16] = layers[8:16]
    positions = torch.arange(length, device=device).unsqueeze(0)
    rotary = rope_matrix(lm.compute_freqs_cis(positions, device))
    buffers = lm.init_decode_buffers(1, device, dtype, len(layers))

    # A shallow nn.Module copy shares its module registry. Shadow the lookup
    # on this instance without registering or replacing any shared submodule.
    view = private_view(lm)
    object.__setattr__(view, "embed_tokens", lambda tokens, out_dtype: embeddings)
    answers = embeddings[:, -frames:]
    before = answers.clone()
    with ExitStack() as cleanup:
        state = ModelState()
        cleanup.callback(state.release)
        cleanup.callback(prefetch.cleanup_prefetch_queues)
        caches = Qwen35.init_layer_caches(lm.config, layers, 1, length, device, dtype)
        # Keep only the cache list in this frame. On failure a traceback can
        # outlive state.release() and would keep the managed model resident.
        active = KVCacheModel(caches).load(state, device).caches
        # Loading the cache can evict the entire CLIP and remove the LoRA.
        # Retry a full eviction once, before any layer runs. Reloading CLIP
        # must not in turn evict all or part of the writable cache.
        if not clip.patcher.is_injected and clip.patcher not in mm.loaded_models():
            cache_size = state.patcher.loaded_size()
            clip.load_model()
            if state.patcher not in mm.loaded_models() or state.patcher.loaded_size() != cache_size:
                raise RuntimeError(
                    "Reloading the ACE audio tokenizer LoRA displaced its KV cache. Free memory and retry."
                )
        _require_lora(clip)
        last = view.step(positions, layers, active, rotary, buffers)

    hidden = lm.norm(answers)[0].float()
    if not (torch.isfinite(answers).all() & torch.isfinite(hidden).all()):
        raise ValueError("Non-finite ACE reference embeddings")

    # v0.50.0 writes every row in place and returns only the normalized last
    # one. Never classify stale inputs if that private contract changes.
    if (not torch.is_tensor(last) or (answers == before).all(dim=-1).any()
            or not torch.equal(last, lm.norm(answers[:, -1:]))):
        raise RuntimeError("Incompatible FlashLM.step: expected in-place audio rows and the normalized last row")
    return hidden


def tokenize(clip, projector, latent, words):
    lm = clip.cond_stage_model.lm
    tokenizer = clip.tokenizer.lm
    device, dtype = latent.device, torch.bfloat16

    def rows(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        return lm.embed_tokens(torch.tensor(ids, device=device), out_dtype=dtype)

    caption = "Solo singing voice, a cappella, no instruments" if words else "A song"
    lead = f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n# Caption\n{caption}\n\n"
    if words:
        lead += f"# Lyric\n{words}\n\n"
    head = rows(lead + "# Audio\n")
    tail = rows("<|im_end|>\n<|im_start|>assistant\n\n")
    audio = (latent - projector["mean"]) / projector["std"]
    for i in (0, 2, 4):
        audio = F.linear(audio, projector[f"net.{i}.weight"], projector[f"net.{i}.bias"])
        if i != 4:
            audio = F.gelu(audio)
    audio = audio.to(dtype)
    x = torch.cat([head, audio, tail, audio + projector["slot"].to(dtype)])[None]

    hidden = _audio_rows(clip, x, len(latent))
    vocab = lm.embed_tokens(torch.arange(MUSIC_START, VOCAB, device=device), out_dtype=dtype)
    return (hidden @ vocab.float().T).argmax(dim=-1).cpu()
