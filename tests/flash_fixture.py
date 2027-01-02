"""CPU-only ComfyUI v0.50.0 integration fixture. No checkpoint, server or audio files."""

import contextlib
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from comfy.cli_args import args

args.cpu = True
import torch
import nodes  # noqa: F401 - Initialize the ComfyUI runtime before loading model classes.
import folder_paths
from safetensors.torch import save_file
import comfy.sd
import comfy.supported_models
from comfy.text_encoders import ace_music_flash as flash
from comfy.text_encoders.qwen35 import Qwen35Config
from comfy.ldm.ace import music_flash as dit

torch.set_num_threads(1)
comfy.utils.PROGRESS_BAR_ENABLED = False
cpu = torch.device("cpu")
ops = comfy.ops.manual_cast
W = 16


def config(width, layers):
    return Qwen35Config(
        hidden_size=width,
        intermediate_size=width * 2,
        num_hidden_layers=layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=width,
        partial_rotary_factor=1.0,
        layer_types=["full_attention"] * layers,
        vocab_size=flash.VOCAB,
    )


class Codec:
    def encode(self, text, **kwargs):
        ids = []
        for part in re.split(r"(<[|]\d{5}[|]>)", text):
            if part.startswith("<|") and part[2:7].isdigit():
                ids.append(flash.MUSIC_START + int(part[2:7]))
            else:
                ids.extend(part.encode())
        return SimpleNamespace(ids=ids)

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class Tokenizer(flash.AceMusicFlashTokenizer):
    def __init__(self, **kwargs):
        self.lm, self.dit = Codec(), Codec()


class NarrowLMOps(ops):
    """Keep Flash's position table length while reducing its hard-coded channel width."""

    @staticmethod
    def Linear(inputs, outputs, **kwargs):
        return ops.Linear(W if inputs == 2048 else inputs, W if outputs == 2048 else outputs, **kwargs)

    @staticmethod
    def Embedding(count, width, **kwargs):
        return ops.Embedding(count, W if width == 2048 else width, **kwargs)


class TinyLM(flash.FlashLM):
    """Keep all shared-layer visits. Supply valid text for the random LM's plan and ABC stages."""

    # Keep the default plan and score consistent for comparison with the old node.
    plan_tail = b"keyscale: C major\nlanguage: en\n</think>"
    score = b"X:1\nK:C\nz|\n</abc>"

    def __init__(self):
        with patch.object(flash, "Qwen35Config", return_value=config(W, 24)):
            super().__init__(torch.float32, cpu, NarrowLMOps)
        for name in ("scale", "decay"):
            setattr(self, name, torch.nn.Parameter(torch.empty(W)))
        self.calls = []

    def generate_stage(self, prefix, limit, stage, seed, device, dtype, tokenizer, sampling=None, loop_depth=2):
        self.calls.append((stage, list(prefix), seed, sampling or flash.SAMPLING_DEFAULTS[stage], loop_depth))
        if stage == "plan":
            return list(
                b"<think>\ncaption: test\nlanguage: en\n</think>"
                if prefix[-10:] == list(b"assistant\n")
                else self.plan_tail
            )
        if stage == "abc":
            return list(self.score)
        return super().generate_stage(prefix, limit, stage, seed, device, dtype, tokenizer, sampling, loop_depth)


def initialize(module):
    for parameter in module.parameters():
        torch.nn.init.normal_(parameter, std=0.08)
    return module


class Encoder(flash.AceMusicFlashTextEncoder):
    def __init__(self, **kwargs):
        with (
            patch.object(flash, "FlashLM", return_value=TinyLM()),
            patch.object(flash, "Qwen35Config", return_value=config(W, 1)),
        ):
            super().__init__(device=cpu, model_options={"custom_operations": ops})
        self.float()
        initialize(self)


def clip_model():
    return comfy.sd.CLIP(
        SimpleNamespace(params={}, clip=Encoder, tokenizer=Tokenizer),
        model_options={"load_device": cpu, "offload_device": cpu},
    )


class NarrowOps:
    """Reduce the real Flash DiT to width 64, retaining its 128-channel audio interface."""

    def Linear(self, input_dim, output_dim, **kwargs):
        dims = {2048: 64, 8192: 256, 1024: W}
        return ops.Linear(dims.get(input_dim, input_dim), dims.get(output_dim, output_dim), **kwargs)

    def Embedding(self, n, width, **kwargs):
        return ops.Embedding(n, 64 if width == 2048 else width, **kwargs)


def model():
    cfg = comfy.supported_models.AceMusicFlash({"dtype": torch.float32})
    cfg.custom_operations = NarrowOps()
    with (
        patch.object(dit, "Qwen35Config", return_value=config(64, 1)),
        patch.object(dit, "RMSNorm", lambda w, *a, **kw: torch.nn.LayerNorm(64)),
    ):
        net = cfg.get_model({}, device=cpu)
    net.diffusion_model.vocal_ref_encoder.null_token = torch.nn.Parameter(torch.zeros(1, 1, 64))
    net.diffusion_model.silence_latents.zero_()
    initialize(net)
    return comfy.model_patcher.ModelPatcher(net, load_device=cpu, offload_device=cpu)


def audio(freq):
    return {
        "waveform": torch.sin(torch.arange(48000 * 5) * (freq * 2 * torch.pi / 48000))[None, None],
        "sample_rate": 48000,
    }


class SyntheticMS2(torch.nn.Module):
    def __init__(self, subspace):
        super().__init__()
        self.register_buffer("subspace", torch.zeros(1, 1))

    def encode(self, wave):
        return wave[0].reshape(-1, 128, 15).mean(-1)


@contextlib.contextmanager
def data(clip):
    with tempfile.TemporaryDirectory() as tmp, patch.object(folder_paths, "models_dir", tmp):
        root = Path(tmp) / "ace_music_v1_flash/audio-encoder"
        (root / "ms2").mkdir(parents=True)
        (root / "tokenizer").mkdir()
        save_file(SyntheticMS2(1).state_dict(), root / "ms2/ms2_latent_encoder.safetensors")
        state = {}
        for name, layer in clip.cond_stage_model.lm.layers.named_modules():
            if isinstance(layer, torch.nn.Linear):
                key = name.replace(".", "/")
                state[key + "/A"] = torch.randn(2, layer.in_features) * 0.001
                state[key + "/B"] = torch.randn(layer.out_features, 2) * 0.001
                if len(state) == 300:
                    break
        assert len(state) == 300
        save_file(state, root / "tokenizer/flash-audiotok-lm-lora.safetensors")
        proj = {"mean": torch.zeros(128), "std": torch.ones(128), "slot": torch.randn(W) * 0.02}
        for i in (0, 2, 4):
            proj[f"net.{i}.weight"] = torch.randn(W, 128 if i == 0 else W) * 0.25
            proj[f"net.{i}.bias"] = torch.zeros(W)
        save_file(proj, root / "tokenizer/flash-audiotok-lm-projector.safetensors")
        dummy = torch.nn.Linear(1, 1)
        yield SimpleNamespace(
            device=cpu,
            first_stage_model=dummy,
            patcher=comfy.model_patcher.ModelPatcher(dummy, load_device=cpu, offload_device=cpu),
        )
