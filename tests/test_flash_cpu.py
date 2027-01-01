"""Opt-in integration tests. Set COMFYUI_DIR to a v0.50.0 checkout with its dependencies installed."""

import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

if not os.environ.get("COMFYUI_DIR"):
    raise unittest.SkipTest("Set COMFYUI_DIR for the reduced Flash CPU tests")
sys.path.insert(0, os.environ["COMFYUI_DIR"])

import flash_fixture as fixture
import execution
import nodes
import torch
from comfy import samplers
from comfy_extras.nodes_ace import AceMusicFlashGenerateABC as ABC, TextEncodeAceMusicFlash as Music


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py")
    pack = importlib.util.module_from_spec(spec)
    sys.modules[name] = pack
    spec.loader.exec_module(pack)
    tokenizer = importlib.import_module(name + ".ace_music_reference.tokenizer")
    tokenizer.LatentEncoder = fixture.SyntheticMS2
    return pack


pack = load(Path(__file__).resolve().parents[1], "reference_test_pack")
# Optionally compare to a clean checkout of the pre-change node as well.
baseline = (
    load(Path(os.environ["ACE_BASELINE_DIR"]), "reference_test_old") if os.getenv("ACE_BASELINE_DIR") else pack
)


class FlashCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(torch.inference_mode())
        torch.manual_seed(14)
        cls.clip = fixture.clip_model()
        cls.model = fixture.model()
        cls.vae = cls.enterClassContext(fixture.data(cls.clip))
        cls.voice = fixture.audio(222)
        cls.style = fixture.audio(141)
        cls.lm = cls.clip.cond_stage_model.lm

    def settings(self, voice=True, style=True, mode="turn"):
        return dict(
            voice_lyrics="test voice",
            voice_start=0,
            voice_end=3,
            style_start=0,
            style_end=3.2,
            style_mode=mode,
            voice_audio=self.voice if voice else None,
            style_audio=self.style if style else None,
        )

    def test_legacy_equivalence(self):
        self.assertEqual(baseline.AceMusicReference.INPUT_TYPES(), pack.AceMusicReference.INPUT_TYPES())
        for voice, style, mode in [(True, False, "slot")] + [
            (v, True, m) for v in (False, True) for m in ("slot", "turn", "both")
        ]:
            with self.subTest(voice=voice, style=style, mode=mode):
                self.compare(self.settings(voice, style, mode))

    def compare(self, settings):
        sample = samplers.sample
        traces = []

        def capture(*args, **kwargs):
            cond, extra = args[2][0]
            traces.append(
                (
                    cond,
                    extra["lyrics"],
                    extra["audio_codes"],
                    kwargs["latent_image"],
                    kwargs["denoise_mask"],
                    args[1],
                    args[7],
                )
            )
            return sample(*args, **kwargs)

        with patch.object(samplers, "sample", capture):
            self.lm.calls.clear()
            original, ranges = baseline.AceMusicReference().generate(
                self.model, self.clip, self.vae, "caption", "new lyrics", 1, 7, **settings
            )
            expected = self.lm.calls.copy()
            self.lm.calls.clear()
            ref, actual_ranges = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **settings)
            cond, seconds = Music.execute(
                ref, "caption", "new lyrics", 1, 7, use_abc=settings["voice_audio"] is not None
            )
            (latent,) = pack.AceMusicReferenceLatent().prepare(cond)
            (sampled,) = nodes.KSampler().sample(self.model, 7, 15, 1.0, "ab3", "simple", cond, cond, latent)
            (song,) = pack.AceMusicReferenceTrim().trim(sampled)
            self.assertEqual(self.lm.calls, expected)  # Includes the exact LM input IDs for every stage.
            self.assertEqual(actual_ranges, ranges)
            self.assertEqual(song.keys(), original.keys())
            self.assertTrue(torch.equal(song["samples"], original["samples"]))
            self.assertTrue(torch.isfinite(song["samples"]).all())
            self.assertEqual(seconds * 25, cond[0][1]["audio_codes"].shape[1])
            mask = latent["noise_mask"]
            self.assertEqual(mask.shape[-1], latent["samples"].shape[-1])
            self.assertEqual(mask.sum().item(), song["samples"].shape[-1])
            self.assertEqual(mask.shape[-1], round(seconds * 25))
            with self.assertRaisesRegex(ValueError, "mask"):
                pack.AceMusicReferenceTrim().trim({**sampled, "noise_mask": torch.ones_like(mask)})
            if baseline is not pack:
                self.lm.calls.clear()
                saved, saved_ranges = pack.AceMusicReference().generate(
                    self.model, self.clip, self.vae, "caption", "new lyrics", 1, 7, **settings
                )
                self.assertEqual(self.lm.calls, expected)
                self.assertEqual(saved_ranges, ranges)
                self.assertTrue(torch.equal(song["samples"], saved["samples"]))
        self.assertEqual(len(traces), 3 if baseline is not pack else 2)
        for trace in traces[1:]:
            for a, b in zip(traces[0], trace, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_official_abc_plan_and_settings(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        self.lm.calls.clear()
        abc, plan = ABC.execute(
            ref,
            "caption",
            "new lyrics",
            0.12,
            7,
            abc_top_k=4,
            loop_depth=1,
            plan_mode={"plan_mode": "generate", "plan_temperature": 0.4},
        )
        self.assertIn("duration: 4.12", plan)
        self.assertEqual(self.lm.calls[0][3].temperature, 0.4)
        self.assertEqual(self.lm.calls[-1][3].top_k, 4)
        self.assertEqual(self.lm.calls[-1][4], 1)
        self.assertIn(b"test voice", bytes(x for x in self.lm.calls[-1][1] if x < 256))
        self.lm.calls.clear()
        cond, seconds = Music.execute(
            ref,
            "caption",
            "new lyrics",
            0.12,
            7,
            abc=abc,
            loop_depth=1,
            plan_mode={"plan_mode": "use supplied plan", "plan": plan},
            music_top_k=3,
        )
        ((stage, ids, seed, sampling, depth),) = self.lm.calls
        self.assertEqual((stage, seed, sampling.top_k, depth), ("music", 8, 3, 1))
        self.assertIn(abc.encode(), bytes(x for x in ids if x < 256))
        self.assertEqual(cond[0][1]["audio_codes"].shape[1], round(seconds * 25))
        self.assertEqual(seconds, 4.12)

    def test_total_limit_and_early_stop(self):
        for voice, length in ((True, 102), (False, 106)):
            ref, _ = pack.AceMusicReferenceClip().prepare(
                self.clip, self.vae, **{**self.settings(voice=voice), "voice_end": 3.04}
            )
            for early in (False, True):

                def stop(prefix, limit, stage, *args, length=length, early=early):
                    self.assertEqual(stage, "music")
                    self.assertEqual(limit + length, 15000)
                    return [3] * (3 if early else limit)

                with self.subTest(voice=voice, early=early), patch.object(self.lm, "generate_stage", stop):
                    cond, seconds = Music.execute(
                        ref,
                        "caption",
                        "new lyrics",
                        600,
                        7,
                        plan_mode={"plan_mode": "use supplied plan", "plan": "bpm: 90"},
                    )
                    frames = length + 3 if early else 15000
                    self.assertEqual(seconds, frames / 25)
                    self.assertEqual(cond[0][1]["audio_codes"].shape, (1, frames))
                    (latent,) = pack.AceMusicReferenceLatent().prepare(cond)
                    self.assertEqual(latent["samples"].shape, (1, 128, frames))
                    mask = latent["noise_mask"]
                    self.assertFalse(mask[..., :length].any())
                    self.assertTrue(mask[..., length:].all())
                    self.assertTrue(
                        torch.equal(latent["samples"][0, :, :length].T, cond[0][1]["ace_music_reference"])
                    )
                    (song,) = pack.AceMusicReferenceTrim().trim(latent)
                    self.assertEqual(song["samples"].shape[-1], frames - length)
                    self.assertNotIn("noise_mask", song)

    def test_failures_and_reuse(self):
        base = self.clip
        original, _ = Music.execute(base, "ordinary", "", 0.12, 8)
        ref, _ = pack.AceMusicReferenceClip().prepare(base, self.vae, **self.settings())
        self.assertIsNot(ref.tokenizer, base.tokenizer)
        self.assertIsNot(ref.cond_stage_model, base.cond_stage_model)
        with self.assertRaisesRegex(ValueError, "original checkpoint"):
            pack.AceMusicReferenceClip().prepare(ref, self.vae, **self.settings())
        with patch.object(self.lm, "generate_stage", side_effect=RuntimeError("injected error")):
            with self.assertRaisesRegex(RuntimeError, "injected error"):
                Music.execute(ref, "caption", "new", 0.12, 8)
        with patch.object(ref.cond_stage_model, "_run_stage", return_value=[1]):
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                Music.execute(
                    ref, "caption", "new", 0.12, 8, plan_mode={"plan_mode": "use supplied plan", "plan": "bpm: 90"}
                )
        with patch.object(base.cond_stage_model, "_plan", lambda incompatible: None):
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                pack.AceMusicReferenceClip().prepare(base, self.vae, **self.settings())
        fresh, _ = Music.execute(base, "ordinary", "", 0.12, 8)
        self.assertNotIn("ace_music_reference", fresh[0][1])
        self.assertTrue(torch.equal(fresh[0][1]["audio_codes"], original[0][1]["audio_codes"]))

    def test_prompt_cache_and_parallel_branches(self):
        class Source:
            INPUT_TYPES = staticmethod(lambda: {"required": {}})
            FUNCTION = "load"
            RETURN_TYPES = ("CLIP", "VAE", "AUDIO", "AUDIO")
            load = staticmethod(lambda: (self.clip, self.vae, self.voice, self.style))

        def entry(name, **inputs):
            return {"class_type": name, "inputs": inputs}

        graph = {"s": entry("Source")}
        for name, index in (("voice", 2), ("style", 3)):
            settings = self.settings()
            del settings["voice_audio"], settings["style_audio"]
            settings[name + "_audio"] = ["s", index]
            graph[name] = entry("AceMusicReferenceClip", clip=["s", 0], vae=["s", 1], **settings)
        for branch in ("s", "voice", "style"):
            graph[branch + "_music"] = entry(
                "TextEncodeAceMusicFlash",
                clip=[branch, 0],
                caption="caption",
                lyrics="new",
                duration=0.12,
                seed=11,
                use_abc=False,
                plan_mode="generate",
            )
        registry = {**pack.NODE_CLASS_MAPPINGS, "TextEncodeAceMusicFlash": Music, "Source": Source}
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, registry):
            executor = execution.PromptExecutor(
                Mock(client_id=None, sockets_metadata={}),
                execution.CacheType.RAM_PRESSURE,
                {"ram": 0, "ram_inactive": 0},
            )
            outputs = ["voice_music", "style_music", "s_music"]

            async def execute_and_read(i):
                run = await executor.execute_async(graph, str(i), execute_outputs=outputs)
                self.assertTrue(run.success, run.status_messages)
                return run, {name: executor.caches.outputs.get_local(name).outputs for name in outputs}

            for i in range(3):
                if i == 2:
                    graph["voice_music"]["inputs"]["seed"] += 1
                self.lm.calls.clear()
                run, results = asyncio.run(execute_and_read(i))
                cached = dict(run.status_messages)["execution_cached"]["nodes"]
                if i:
                    self.assertTrue({"voice", "style", "s", "style_music", "s_music"} <= set(cached))
                    self.assertEqual(sum(call[0] == "music" for call in self.lm.calls), i - 1)
                for name, frames in zip(outputs, (103, 109, 3), strict=True):
                    cond, seconds = results[name]
                    self.assertEqual(seconds[0], frames / 25)
                    self.assertEqual(cond[0][0][1]["audio_codes"].shape[-1], frames)
                    self.assertEqual("ace_music_reference" in cond[0][0][1], name != "s_music")
