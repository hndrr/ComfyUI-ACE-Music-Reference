"""Opt-in integration tests. Set COMFYUI_DIR to a v0.50.0 checkout with its dependencies installed."""

import asyncio
import importlib.util
import io
from itertools import product
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

if not os.environ.get("COMFYUI_DIR"):
    raise unittest.SkipTest("Set COMFYUI_DIR for the reduced Flash CPU tests")
sys.path.insert(0, os.environ["COMFYUI_DIR"])

import flash_fixture as fixture
import av
import execution
import nodes
import torch
import yaml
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

    def test_manual_voice_tail(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = self.voice["waveform"].repeat(1, 1, 2)
        wave[..., 4 * rate:6 * rate] = 0  # A long internal pause before the last phrase.
        audio = {"waveform": wave, "sample_rate": rate}
        wave[..., round(7.56 * rate):9 * rate] = 0.005
        for kind, end, expected in (("voice", 9, 7.64), ("style", 9, 9),
                                    ("voice", 7.85, 7.8), ("voice", 7.86, 7.64),
                                    ("voice", 7.4, 7.4), ("voice", 9.17, 9.16),
                                    ("voice", 9.159999, 9.08)):
            with self.subTest(kind=kind, end=end):
                selected, first, last = passage.select(audio, kind, 1, end)
                self.assertEqual(first, 1)
                self.assertAlmostEqual(last, expected)
                self.assertLessEqual(last, end)
                self.assertEqual(selected.shape[1], round((last - first) * rate) + 26 * passage.SAMPLES_PER_FRAME)
                self.assertFalse(selected[:, -26 * passage.SAMPLES_PER_FRAME:].any())
                self.assertTrue(torch.equal(selected[0, 5 * rate:6 * rate], wave[0, 0, 6 * rate:7 * rate]))
        self.assertEqual(passage.select(audio, "voice", 1.1, 4.14)[1:], (1.1, 4.14))
        settings = dict(self.settings(style=False), voice_audio=audio, voice_start=1, voice_end=9)
        ref, ranges = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **settings)
        self.assertEqual(ranges, "voice: 1.00–7.64 s")
        self.lm.calls.clear()
        cond, seconds = Music.execute(ref, "caption", "new lyrics", 0.12, 7)
        self.assertEqual(len(cond[0][1]["ace_music_reference"]), 166 + 26)
        self.assertEqual(seconds, 7.8)
        self.assertIn(b"duration: 7.8\n", bytes(i for i in self.lm.calls[-1][1] if i < 256))
        wave[..., 3 * rate:] = 0
        self.assertEqual(passage.select(audio, "voice", 1, 9)[1:], (1, 4.04))
        self.assertEqual(passage.select(audio, "voice", 1, 4)[1:], (1, 3.96))

    def test_manual_voice_nonfinite_tail(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = self.voice["waveform"].repeat(1, 1, 2)
        audio = dict(self.voice, waveform=wave)
        wave[..., round(7.56 * rate):] = 0
        wave[..., 9 * rate:] = torch.nan
        self.assertEqual(passage.select(audio, "voice", 1, 9)[1:], (1, 7.64))
        for value in (torch.nan, torch.inf, -torch.inf):
            with self.subTest(value=value):
                wave[..., 8 * rate:9 * rate] = value
                with self.assertRaisesRegex(ValueError, "Invalid or silent voice recording"):
                    passage.select(audio, "voice", 1, 9)

    def test_manual_voice_short_phrase_before_long_silence(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = self.voice["waveform"].repeat(1, 1, 4) * 0.5
        wave[..., :rate] = 0
        tail = wave[..., round(2.5 * rate):]
        rng = torch.Generator().manual_seed(7)
        dither = (torch.rand(tail.shape, generator=rng) - torch.rand(tail.shape, generator=rng)) / 2**15
        for name, signal in (("silence", 0), ("16-bit dither", dither)):
            with self.subTest(tail=name):
                tail[:] = signal
                selected, first, last = passage.select(dict(self.voice, waveform=wave), "voice", 1, 20)
                self.assertEqual((first, last), (1, 4.04))
                separator = passage.SILENCE_FRAMES * passage.SAMPLES_PER_FRAME
                self.assertEqual(selected.shape[1], round(3.04 * rate) + separator)

    def test_manual_voice_single_click_keeps_soft_ending(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        source = self.voice["waveform"].repeat(1, 1, 2) * 0.01
        source[..., 6 * rate:] *= 10 ** (-30 / 20)
        start = 3 * rate + passage.HOP // 2  # Let the click straddle measurement windows.
        for samples in (1, passage.HOP, 2 * passage.HOP):
            with self.subTest(samples=samples):
                wave = source.clone()
                wave[..., start:start + samples] = 1
                audio = dict(self.voice, waveform=wave)
                self.assertEqual(passage.select(audio, "voice", 1, 8)[1:], (1, 7.96))

    def test_manual_voice_keeps_soft_endings(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        for peak, drop in ((1, 28), (0.5, 28), (0.5, 40), (0.5, 50), (0.003, 12), (0.002, 12), (0.01, 28)):
            with self.subTest(peak=peak, drop=drop):
                wave = self.voice["waveform"].repeat(1, 1, 2) * peak
                wave[..., 6 * rate:] *= 10 ** (-drop / 20)
                audio = {"waveform": wave, "sample_rate": rate}
                selected, first, last = passage.select(audio, "voice", 1, 8)
                self.assertEqual((first, last), (1, 7.96))
                self.assertTrue(torch.equal(selected[0, 6 * rate:6 * rate + 100], wave[0, 0, 7 * rate:7 * rate + 100]))
                wave[..., round(7.56 * rate):] = 0
                self.assertEqual(passage.select(audio, "voice", 1, 9)[1:], (1, 7.64))

    def test_manual_voice_tail_levels(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = self.voice["waveform"].repeat(1, 1, 2) * 0.5
        tail = wave[..., round(7.56 * rate):]
        rng = torch.Generator().manual_seed(7)
        dither = torch.rand(tail.shape, generator=rng) - torch.rand(tail.shape, generator=rng)
        noise = torch.randn(tail.shape, generator=rng)
        tone = tail.clone() / tail.square().mean().sqrt()
        impulse = torch.zeros_like(tail)
        impulse[..., round(1.43 * rate)] = 1
        for name, signal, expected in (
            ("silence", 0, 7.64),
            ("16-bit dither", dither / 2**15, 7.64),
            ("24-bit dither", dither / 2**23, 7.64),
            ("-140 dBFS", noise * 1e-7, 7.64),
            ("one 16-bit step", impulse / 2**15, 7.64),
            ("one quiet sample", impulse * 0.0001, 7.64),
            ("-80 dBFS with DC", 0.005 + noise * 1e-4, 7.64),
            ("-75 dBFS leakage", tone * 10**(-75 / 20), 7.64),
            ("-65 dBFS", noise * 10**(-65 / 20), 9),
        ):
            with self.subTest(name=name):
                tail[:] = signal
                audio = dict(self.voice, waveform=wave)
                self.assertEqual(passage.select(audio, "voice", 1, 9)[1:], (1, expected))

        # Only the right channel has a sound, in the final partial frame pair.
        tail.zero_()
        stereo = wave.repeat(1, 2, 1)
        stereo[0, 1, round(8.98 * rate):round(8.99 * rate)] = tone[0, 0, :passage.HOP] * 10**(-68 / 20)
        self.assertEqual(passage.select(dict(self.voice, waveform=stereo), "voice", 1, 8.99)[1:], (1, 8.92))

    def test_manual_voice_silence_thresholds(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        # Equal positive and negative samples give each window a known AC RMS.
        signal = torch.tensor([1.0, -1.0]).repeat(5 * rate)[None, None]
        for main_db, tail_db, expected in ((-10, -70, 7.64), (-10, -69.9, 9), (-40, -85, 7.64), (-40, -84.9, 9)):
            with self.subTest(main_db=main_db, tail_db=tail_db):
                wave = signal * 10**(main_db / 20)
                end = round(7.56 * rate)
                wave[..., end:] = signal[..., end:] * 10**(tail_db / 20)
                self.assertEqual(passage.select(dict(self.voice, waveform=wave), "voice", 1, 9)[1:], (1, expected))

    def test_manual_voice_after_lossy_compression(self):
        passage = pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = self.voice["waveform"].repeat(1, 1, 2) * 0.5
        tail = wave[..., round(7.56 * rate):]
        noise = torch.randn(tail.shape, generator=torch.Generator().manual_seed(24)) * 1e-4
        for fmt, codec in (("mp3", "libmp3lame"), ("mp4", "aac"), ("ogg", "libopus")):
            for silent in (True, False):
                with self.subTest(codec=codec, silent=silent):
                    if codec not in av.codecs_available:
                        self.skipTest(f"PyAV lacks {codec}")
                    tail[:] = 0 if silent else noise
                    buffer = io.BytesIO()
                    with av.open(buffer, mode="w", format=fmt) as container:
                        stream = container.add_stream(codec, rate=rate, layout="mono", bit_rate=128000)
                        frame = av.AudioFrame.from_ndarray(wave[0].numpy(), format="fltp", layout="mono")
                        frame.sample_rate, frame.pts = rate, 0
                        for packet in stream.encode(frame):
                            container.mux(packet)
                        for packet in stream.encode(None):
                            container.mux(packet)
                    buffer.seek(0)
                    with av.open(buffer) as container:
                        decoded = torch.cat([torch.from_numpy(f.to_ndarray()) for f in container.decode(audio=0)], -1)
                    audio = dict(self.voice, waveform=decoded[None])
                    self.assertEqual(passage.select(audio, "voice", 1, 9)[1:], (1, 7.64))

    def test_voice_end_after_resampling(self):
        passage = pack.ace_music_reference.passage
        rate = 44100
        wave = torch.sin(torch.arange(10 * rate) * (222 * 2 * torch.pi / rate))[None, None]
        audio = {"waveform": wave, "sample_rate": rate}
        # The two end times round to the same sample, but only one admits the last frame pair.
        for end, expected in ((9.16, 9.16), (9.159999, 9.08)):
            with self.subTest(end=end):
                selected, first, last = passage.select(audio, "voice", 1, end)
                self.assertEqual((first, last), (1, expected))
                self.assertEqual(selected.shape[1], round((expected - 1) * passage.SAMPLE_RATE) +
                                 passage.SILENCE_FRAMES * passage.SAMPLES_PER_FRAME)

    def test_abc_plan_and_settings(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        score = "X:1\nM:6/8\nQ:3/8=80\nK:Bb minor\nz|\n"
        self.enterContext(patch.object(self.lm, "score", (score + "</abc>").encode()))
        self.enterContext(patch.object(self.lm, "plan_tail", b"bpm: 176\nkeyscale: C major\nlanguage: ja\n</think>"))
        generate = self.enterContext(patch.object(self.lm, "generate_stage", wraps=self.lm.generate_stage))
        self.lm.calls.clear()
        abc, plan = ABC.execute(
            ref,
            "caption",
            "new lyrics",
            0.12,
            7,
            max_abc_tokens=128,
            abc_top_k=4,
            loop_depth=1,
            plan_mode={"plan_mode": "generate", "plan_temperature": 0.4},
        )
        self.assertEqual(abc, score)
        self.assertEqual(plan, "caption: test\nduration: 4.12\nbpm: 120\nkeyscale: B♭ minor\nlanguage: ja\ntimesignature: 6")
        self.assertEqual([call[0] for call in self.lm.calls], ["plan", "plan", "abc"])
        self.assertEqual(generate.call_args.args[1], 128)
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
        self.assertIn(f"{plan}\n</think>\n<abc>\n{abc}</abc>".encode(), bytes(x for x in ids if x < 256))
        self.assertEqual(cond[0][1]["audio_codes"].shape[1], round(seconds * 25))
        self.assertEqual(seconds, 4.12)

    def test_score_in_music_and_dit(self):
        score = "X:1\nM:3/4\nQ:1/4=86\nK:F#m\nz|\n"
        self.enterContext(patch.object(self.lm, "score", (score + "</abc>").encode()))
        self.enterContext(patch.object(self.lm, "plan_tail", b"bpm: 176\ntimesignature: 2\nlanguage: ja\n</think>"))
        dit = self.clip.tokenizer.dit
        encode = self.enterContext(patch.object(dit, "encode", wraps=dit.encode))
        for voice in (True, False):
            ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(voice=voice))
            for abc, supplied in product(("", score), ("", "bpm: 99\ncaption: test\nlanguage: ja")):
                with self.subTest(voice=voice, internal=not abc, supplied=bool(supplied)):
                    self.lm.calls.clear()
                    encode.reset_mock()
                    mode = {"plan_mode": "use supplied plan", "plan": supplied} if supplied else None
                    Music.execute(ref, "caption", "new lyrics", 0.12, 7, abc=abc, use_abc=not abc,
                                  plan_mode=mode, abc_top_k=5)
                    stages = ([] if supplied else ["plan", "plan"]) + ([] if abc else ["abc"]) + ["music"]
                    self.assertEqual([c[0] for c in self.lm.calls], stages)
                    if not abc:
                        self.assertEqual(self.lm.calls[-2][3].top_k, 5)
                    prompt = bytes(i for i in self.lm.calls[-1][1] if i < 256).decode()
                    self.assertIn(f"\n<abc>\n{score}</abc>", prompt)
                    caption, lyrics = [call.args[0] for call in encode.call_args_list]
                    for field in ("bpm: 99" if supplied else "bpm: 86", "keyscale: F# minor", "timesignature: 3"):
                        self.assertIn(field + "\n", prompt)
                        self.assertIn("- " + field + "\n", caption)
                    self.assertIn("# Caption\ntest\n", caption)
                    self.assertIn("# Languages\nja\n\n# Lyric\nnew lyrics", lyrics)
                    self.assertNotIn("test voice", lyrics)

    def test_supplied_flow_and_empty_plans(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
        for supplied in ("<think>\n</think>", "# comment", "{}", "{caption: test, bpm: 88}"):
            with self.subTest(supplied=supplied):
                mode = {"plan_mode": "use supplied plan", "plan": supplied}
                abc, plan = ABC.execute(ref, "caption", "new lyrics", 0.12, 7, plan_mode=mode)
                self.assertIn("duration: 4.12", plan)
                self.assertIn("keyscale: C major", plan)
                if "bpm" in supplied:
                    self.assertIn("bpm: 88", plan)
                Music.execute(ref, "caption", "new lyrics", 0.12, 7, abc=abc, plan_mode=mode)
                prompt = bytes(i for i in self.lm.calls[-1][1] if i < 256).decode()
                self.assertIn(plan + "\n</think>", prompt)

    def test_invalid_flow_plan_uses_flash_validation(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(voice=False))
        mode = {"plan_mode": "use supplied plan", "plan": "{[1, 2]: 3}"}
        with self.assertRaises(yaml.YAMLError) as expected:
            Music.execute(self.clip, "caption", "new lyrics", 8, 7, plan_mode=mode)
        with self.assertRaises(type(expected.exception)) as actual:
            Music.execute(ref, "caption", "new lyrics", 8, 7, plan_mode=mode)
        self.assertEqual(str(actual.exception), str(expected.exception))

    def test_abc_marker_inside_quoted_caption(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(voice=False))
        supplied = 'caption: "first\n<abc>\nlast"\nbpm: 88'
        mode = {"plan_mode": "use supplied plan", "plan": supplied}
        abc, plan = ABC.execute(ref, "caption", "new lyrics", 0.12, 7, plan_mode=mode)
        self.assertEqual(abc, "X:1\nK:C\nz|\n")
        self.assertEqual(plan, supplied + "\nduration: 0.12\nkeyscale: C major")

    def test_unchanged_abc_and_disabled_score(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(voice=False))
        supplied = "caption: test\nkeyscale: A minor"
        mode = {"plan_mode": "use supplied plan", "plan": supplied}
        codec = self.clip.tokenizer.lm
        with patch.object(codec, "encode", wraps=codec.encode) as encode:
            abc, plan = ABC.execute(ref, "caption", "new lyrics", 0.12, 7, plan_mode=mode)
        self.assertEqual(plan, supplied + "\nduration: 0.12")
        self.assertIn("K:C", abc)
        # Flash encodes its output once. The reference must not re-encode the unchanged plan.
        self.assertEqual(sum(call.args[0].endswith("</abc>") for call in encode.call_args_list), 1)
        self.lm.calls.clear()
        with patch.object(pack.ace_music_reference.reference, "plan_following_score") as follow:
            Music.execute(ref, "caption", "new lyrics", 0.12, 7, use_abc=False, plan_mode=mode)
        follow.assert_not_called()
        self.assertEqual([call[0] for call in self.lm.calls], ["music"])

    def test_generate_passes_through_non_score_output(self):
        with patch.object(self.clip.cond_stage_model, "generate") as generate:
            ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
        for use_abc, text in ((True, "plain output"), (False, "<think>\nbpm: 90\n</think>\n<abc>\nQ:86\nK:C\n</abc>")):
            with self.subTest(use_abc=use_abc):
                generate.return_value = list(text.encode())
                tokens = ref.tokenize("caption", lyrics="new lyrics", use_abc=use_abc)
                self.assertIs(ref.generate(tokens), generate.return_value)

    def test_missing_score_token_keys_report_incompatibility(self):
        original = self.clip.tokenizer.tokenize_with_weights

        def missing(*args, **kwargs):
            tokens = original(*args, **kwargs)
            del tokens[key]
            return tokens

        for key in ("plan", "abc", "use_abc"):
            with self.subTest(key=key), patch.object(self.clip.tokenizer, "tokenize_with_weights", missing):
                ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
                with self.assertRaisesRegex(RuntimeError, "Check the ComfyUI version"):
                    ref.tokenize("caption", lyrics="new lyrics")

    def test_generated_plan_variants_in_abc_and_music(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
        score = "X:1\nQ:1/4=86\nK:G\nz|\n"
        self.enterContext(patch.object(self.lm, "score", (score + "</abc>").encode()))
        generate = self.lm.generate_stage

        def stage(prefix, limit, stage, *args, **kwargs):
            if stage == "plan":
                return list(plan.encode())
            return generate(prefix, limit, stage, *args, **kwargs)

        self.enterContext(patch.object(self.lm, "generate_stage", stage))
        dit = self.clip.tokenizer.dit
        encode = self.enterContext(patch.object(dit, "encode", wraps=dit.encode))
        for fields in ("<think>\nbpm: 90\nbpm: 91", "bpm: 90", "  bpm: 90\nbpm: 91"):
            plan = fields + "\ncaption: test\nduration: 4.12\n</think>"
            with self.subTest(fields=fields):
                abc, updated = ABC.execute(ref, "caption", "new lyrics", 0.12, 7)
                self.assertEqual(abc, score)
                self.assertEqual(updated.count("bpm:"), 1)
                self.assertIn("bpm: 86\n", updated)
                encode.reset_mock()
                Music.execute(ref, "caption", "new lyrics", 0.12, 7, abc=score)
                prompt = bytes(i for i in self.lm.calls[-1][1] if i < 256).decode()
                self.assertIn(updated + "\n</think>", prompt)
                self.assertIn("- bpm: 86\n", encode.call_args_list[0].args[0])

    def test_supplied_plan_only_overrides_with_values(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
        score = "M:3/4\nQ:1/4=86\nK:G\nz|\n"
        dit = self.clip.tokenizer.dit
        encode = self.enterContext(patch.object(dit, "encode", wraps=dit.encode))
        for supplied, expected in (
            ("bpm:\nkeyscale: N/A\ntimesignature: ''", ("bpm: 86", "keyscale: G major", "timesignature: 3")),
            ("bpm: 99\nkeyscale: A minor\ntimesignature: 4", ("bpm: 99", "keyscale: A minor", "timesignature: 4")),
        ):
            with self.subTest(supplied=supplied):
                encode.reset_mock()
                mode = {"plan_mode": "use supplied plan", "plan": "caption: x\n" + supplied}
                Music.execute(ref, "caption", "new lyrics", 0.12, 7, abc=score, plan_mode=mode)
                prompt = bytes(i for i in self.lm.calls[-1][1] if i < 256).decode()
                for field in expected:
                    self.assertIn(field + "\n", prompt)
                    self.assertIn("- " + field + "\n", encode.call_args_list[0].args[0])

    def test_abc_dit_uses_reference_execution_device(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(voice=False))
        encoder = ref.cond_stage_model
        original = self.clip.cond_stage_model
        device = torch.device("cpu:0")  # Distinguishable from the original unindexed CPU.
        encoder.set_clip_options({"execution_device": device})
        self.assertNotEqual(original.execution_device, device)
        tokens = ref.tokenize("caption", duration=0.12, plan="caption: test", abc="K:C\nz|")
        with patch.object(type(encoder), "encode_token_weights", autospec=True,
                          side_effect=type(encoder).encode_token_weights) as encode:
            encoder.encode_token_weights(tokens)
        encode.assert_called_once()
        self.assertEqual(encode.call_args.args[0].execution_device, device)
        self.assertNotEqual(original.execution_device, device)

    def test_voice_retries_only_music(self):
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        self.lm.calls.clear()
        self.enterContext(patch.object(self.lm, "score", b"Q:95\nK:C\nz|\n</abc>"))
        # The 3-token stop observed with a voice clip, then empty and near-threshold stops.
        with patch.object(fixture.flash.FlashLM, "generate_stage", side_effect=[[1] * 3, [], [2] * 24, [4] * 25]):
            cond, _ = Music.execute(ref, "caption", "new lyrics", 8, 2**64 - 2, use_abc=True, music_top_k=3)
        music = [call for call in self.lm.calls if call[0] == "music"]
        self.assertEqual([call[2] for call in music], [2**64 - 1, 0, 1, 2])
        self.assertEqual([call[0] for call in self.lm.calls], ["plan", "plan", "abc"] + ["music"] * 4)
        self.assertIn(b"bpm: 95\n", bytes(i for i in music[0][1] if i < 256))
        for call in music[1:]:
            self.assertEqual(call[1], music[0][1])  # Same prompt, score and voice IDs.
            self.assertEqual(call[3:], music[0][3:])
        extra = cond[0][1]
        self.assertEqual(extra["audio_codes"][0, len(extra["ace_music_reference"]):].tolist(), [4] * 25)

    def test_voice_retry_limit(self):
        with (patch.object(fixture.flash.FlashLM, "generate_stage", return_value=[1] * 3) as music,
              patch.object(nodes.KSampler, "sample") as sample,
              self.assertRaisesRegex(RuntimeError, "6 consecutive seeds.*seed at least 6 away.*voice passage")):
            pack.AceMusicReference().generate(
                self.model, self.clip, self.vae, "caption", "new lyrics", 8, 7, **self.settings(style=False)
            )
        self.assertEqual([call.args[3] for call in music.call_args_list], [8, 9, 10, 11, 12, 13])
        sample.assert_not_called()

    def test_song_limit_and_early_stop(self):
        # Model the longest input without generating 15,000 tokens in a unit test.
        for voice in (True, False):
            settings = self.settings(voice=voice, style=not voice)
            kind = "voice" if voice else "style"
            settings[kind + "_audio"] = {"waveform": self.voice["waveform"].repeat(1, 1, 4), "sample_rate": 48000}
            settings[kind + "_end"] = 20
            ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **settings)
            for duration, early in ((570, False), (579, False), (600, False), (600, True)):
                with self.subTest(voice=voice, duration=duration, early=early):
                    frames = duration * 25
                    if early:
                        frames = 25 if voice else 3
                    with patch.object(self.lm, "generate_stage", return_value=[3] * frames) as generate:
                        cond, seconds = Music.execute(
                            ref,
                            "caption",
                            "new lyrics",
                            duration,
                            7,
                            plan_mode={"plan_mode": "use supplied plan", "plan": "bpm: 90"},
                        )
                    generate.assert_called_once()
                    ids, limit, stage = generate.call_args.args[:3]
                    self.assertEqual((limit, stage), (duration * 25, "music"))
                    planned = min(duration + 526 / 25, 600) if voice else duration
                    self.assertIn(f"duration: {planned:g}\n".encode(), bytes(i for i in ids if i < 256))
                    self.assertEqual(seconds, (526 + frames) / 25)
                    self.assertEqual(cond[0][1]["audio_codes"].shape, (1, 526 + frames))
                    (latent,) = pack.AceMusicReferenceLatent().prepare(cond)
                    self.assertEqual(latent["samples"].shape, (1, 128, 526 + frames))
                    mask = latent["noise_mask"]
                    self.assertFalse(mask[..., :526].any())
                    self.assertTrue(mask[..., 526:].all())
                    self.assertTrue(
                        torch.equal(latent["samples"][0, :, :526].T, cond[0][1]["ace_music_reference"])
                    )
                    (song,) = pack.AceMusicReferenceTrim().trim(latent)
                    self.assertEqual(song["samples"].shape[-1], frames)
                    self.assertNotIn("noise_mask", song)

    def test_position_table(self):
        table = self.lm.initial_state.num_embeddings
        self.assertEqual(table, 24576)
        with self.assertRaisesRegex(ValueError, "position table"):
            pack.ace_music_reference.tokenizer._audio_rows(self.clip, torch.zeros(1, table + 1, fixture.W), 2)

        # Let the ComfyUI LM enforce its actual limit, including the appended voice IDs.
        ref, _ = pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings(style=False))
        options = dict(plan_mode={"plan_mode": "use supplied plan", "plan": "bpm: 90"})
        with patch.object(self.lm, "generate_stage", return_value=[1] * 25) as stage:
            Music.execute(ref, "caption", "words", 600, 7, abc="z", **options)
        space = table - len(stage.call_args.args[0])
        # Skip quadratic attention for this near-full prefix. The real generate_stage
        # should run just once for the one remaining position, then reject a full table.
        with patch.object(self.lm, "step", return_value=torch.ones(1, 1, fixture.W)) as step:
            cond, _ = Music.execute(ref, "caption", "words", 600, 7, abc="z" * space, **options)
            self.assertEqual(step.call_count, 1)
            self.assertEqual(cond[0][1]["audio_codes"].shape[1], 101)
            with self.assertRaisesRegex(ValueError, "position table"):
                Music.execute(ref, "caption", "words", 600, 7, abc="z" * (space + 1), **options)
            self.assertEqual(step.call_count, 1)

    def test_warm_combined_projection_does_not_skip_lora(self):
        tokenizer = pack.ace_music_reference.tokenizer
        group = self.lm.layers[0].self_attn.combined_qkv
        for layer in group.linears:
            self.enterContext(patch.object(layer, "_v_signature", None, create=True))

        # Simulate one INT8 group on CPU. ComfyUI chooses the layout on a
        # residency miss, then reuses it even if the forward hooks change.
        combined = None

        def project(x):
            nonlocal combined
            missing = [m._v_signature is None for m in group.linears]
            self.assertIn(sum(missing), (0, len(missing)))
            if any(missing):
                combined = not any(m.comfy_force_forward for m in group.linears)
                for m in group.linears:
                    m._v_signature = object()
            if combined:
                return torch.nn.functional.linear(x, torch.cat([m.weight for m in group.linears]).to(x))
            return NotImplemented

        self.enterContext(patch.object(group, "forward", project))
        original, _ = Music.execute(self.clip, "ordinary", "", 0.12, 8)
        self.assertTrue(combined)
        seen = set()
        response = tokenizer.LoRAAdapter.h

        def record(adapter, *args):
            seen.add(adapter)
            return response(adapter, *args)

        def check_restored():
            self.assertFalse(combined)
            self.assertTrue(all(m._v_signature is None for m in group.linears))
            plain, _ = Music.execute(self.clip, "ordinary", "", 0.12, 8)
            self.assertTrue(combined)
            self.assertTrue(torch.equal(plain[0][1]["audio_codes"], original[0][1]["audio_codes"]))

        prepare = pack.AceMusicReferenceClip().prepare
        with patch.object(tokenizer.LoRAAdapter, "h", record):
            prepare(self.clip, self.vae, **self.settings(style=False))
        self.assertEqual(len(seen), 150)
        check_restored()

        for error in (torch.OutOfMemoryError, tokenizer.mm.InterruptProcessingException):
            with self.subTest(error=error):
                with patch.object(tokenizer.LoRAAdapter, "h", side_effect=error), self.assertRaises(error):
                    prepare(self.clip, self.vae, **self.settings(style=False))
                check_restored()

        # The group is still warm, but a renamed attribute hides it from invalidation.
        for layer in group.linears:
            self.enterContext(patch.object(layer, "_combined_linear", None))
        layers = [m for m in self.lm.layers.modules() if isinstance(m, torch.nn.Linear)]
        forwards = [m.forward for m in layers]
        with self.assertRaisesRegex(RuntimeError, "147 of 150 LoRA adapters.*voice"):
            prepare(self.clip, self.vae, **self.settings())
        self.assertIn(self.clip.patcher, tokenizer.mm.loaded_models())
        self.assertEqual([m.forward for m in layers], forwards)
        plain, _ = Music.execute(self.clip, "ordinary", "", 0.12, 8)
        self.assertTrue(torch.equal(plain[0][1]["audio_codes"], original[0][1]["audio_codes"]))

    def test_lora_execution_is_checked_per_reference(self):
        tokenizer = pack.ace_music_reference.tokenizer
        tokenize = tokenizer.tokenize
        group = self.lm.layers[0].self_attn.combined_qkv

        def skip_style_qkv(clip, projector, latent, words):
            if words:
                return tokenize(clip, projector, latent, words)
            weight = torch.cat([m.weight for m in group.linears])
            with patch.object(group, "forward", lambda x: torch.nn.functional.linear(x, weight.to(x))):
                return tokenize(clip, projector, latent, words)

        with patch.object(tokenizer, "tokenize", skip_style_qkv):
            with self.assertRaisesRegex(RuntimeError, "147 of 150 LoRA adapters.*style"):
                pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())

    def test_clip_eviction_during_cache_load(self):
        from comfy import model_management as mm
        from comfy.text_encoders.llama import KVCacheModel

        tokenizer = pack.ace_music_reference.tokenizer
        wave, _, _ = pack.ace_music_reference.passage.select(self.voice, "voice", 0, 3)
        clips = {"voice": (wave, "test voice")}
        load = KVCacheModel.load
        original, _ = Music.execute(self.clip, "ordinary", "", 0.12, 8)
        layers = [m for m in self.lm.layers.modules() if isinstance(m, torch.nn.Linear)]
        forwards = [m.forward for m in layers]

        def encode():
            return tokenizer.encode_references(self.clip, self.vae, clips)["voice"][1]

        def evict(cache, state, device):
            result = load(cache, state, device)
            adapted = next(p for p in mm.loaded_models() if p.model is self.clip.cond_stage_model)
            self.assertTrue(adapted.is_injected)
            if failure == "ejected":
                adapted.eject_model()  # Still resident, but the hooks are gone.
            else:
                mm.unload_model_and_clones(adapted)
            self.assertFalse(adapted.is_injected)
            if failure == "cache":
                mm.unload_model_and_clones(state.patcher)
            return result

        expected = encode()
        self.assertEqual(len(expected), 100)
        for failure in (None, "ejected", "cache"):
            with self.subTest(failure=failure), patch.object(KVCacheModel, "load", evict):
                if failure is None:
                    self.assertTrue(torch.equal(encode(), expected))
                else:
                    with patch.object(self.lm, "step") as step, self.assertRaisesRegex(RuntimeError, "LoRA"):
                        encode()
                    step.assert_not_called()
            self.assertIn(self.clip.patcher, mm.loaded_models())
            self.assertEqual([m.forward for m in layers], forwards)
            plain, _ = Music.execute(self.clip, "ordinary", "", 0.12, 8)
            self.assertTrue(torch.equal(plain[0][1]["audio_codes"], original[0][1]["audio_codes"]))

    def test_lora_lost_at_end_of_conversion(self):
        tokenizer = pack.ace_music_reference.tokenizer
        tokenize = tokenizer.tokenize

        def lose_lora(clip, *args):
            tokens = tokenize(clip, *args)
            clip.patcher.eject_model()
            return tokens

        with patch.object(tokenizer, "tokenize", side_effect=lose_lora) as convert:
            with self.assertRaisesRegex(RuntimeError, "LoRA"):
                pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
            convert.assert_called_once()  # Stop before converting the second reference.
        pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())

    def test_nonfinite_last_layer_is_not_an_api_error(self):
        def invalidate(layer, inputs, output):
            inputs[0][:, -1].fill_(float("nan"))

        with self.lm.layers[-1].register_forward_hook(invalidate):
            with self.assertRaisesRegex(ValueError, "Non-finite ACE reference embeddings"):
                pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())

    def test_incompatible_step_fails_before_loading_weights(self):
        with (
            patch.object(self.lm, "step", lambda a, b, c, d, e, required: None),
            patch.object(pack.ace_music_reference.tokenizer, "encode_references") as encode,
            self.assertRaisesRegex(RuntimeError, "Check the ComfyUI version"),
        ):
            pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        encode.assert_not_called()

    def test_prefill_requires_written_rows_and_preserves_lm(self):
        lm = self.lm
        original = lm.embed_tokens
        before = dict(lm._modules)

        def detached(view, ids, layers, caches, rotary, buffers):
            x = view.embed_tokens(ids, out_dtype=buffers[0].dtype).clone()
            return view.norm(x[:, -1:] + 1)

        def last_only(view, ids, layers, caches, rotary, buffers):
            x = view.embed_tokens(ids, out_dtype=buffers[0].dtype)
            return view.norm(x[:, -1:].add_(1))

        def wrong_result(view, ids, layers, caches, rotary, buffers):
            x = view.embed_tokens(ids, out_dtype=buffers[0].dtype)
            x.add_(1)
            return view.norm(x[:, -1:]) + 1

        for incompatible in (detached, last_only, wrong_result):
            with (
                self.subTest(step=incompatible.__name__),
                patch.object(type(lm), "step", incompatible),
                self.assertRaisesRegex(RuntimeError, "FlashLM.step"),
            ):
                pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        self.assertIs(lm.embed_tokens, original)
        self.assertEqual(lm._modules, before)
        self.assertNotIn("embed_tokens", vars(lm))
        self.assertNotIn("step", vars(lm))
        pack.AceMusicReferenceClip().prepare(self.clip, self.vae, **self.settings())
        self.assertIs(lm.embed_tokens, original)

    def test_hybrid_reference_tokens(self):
        # Keep the checkpoint's linear/full attention mix during prefill.
        # Single-token CPU decoding uses the all-attention fixture in the other tests.
        config = fixture.config

        def hybrid(width, layers):
            cfg = config(width, layers)
            if layers == 24:
                cfg.layer_types = fixture.Qwen35Config().layer_types
                cfg.linear_num_key_heads = cfg.linear_num_value_heads = 1
                cfg.linear_key_head_dim = cfg.linear_value_head_dim = width
            return cfg

        with patch.object(fixture, "config", hybrid):
            clip = fixture.clip_model()
        clips = {}
        for kind, audio in (("voice", self.voice), ("style", self.style)):
            source = dict(audio, waveform=audio["waveform"].repeat(1, 1, 4))
            wave, _, _ = pack.ace_music_reference.passage.select(source, kind, 0, 20)
            clips[kind] = wave, "test voice" if kind == "voice" else ""
        with fixture.data(clip) as vae:
            old = baseline.ace_music_reference.tokenizer.encode_references(clip, vae, clips)
            new = pack.ace_music_reference.tokenizer.encode_references(clip, vae, clips)
        for kind in clips:
            self.assertEqual(len(new[kind][1]), 526)
            self.assertTrue(torch.equal(old[kind][1], new[kind][1]))

    def test_signature_compatibility(self):
        check = pack.ace_music_reference.reference.check_clip

        def compatible(a, b, c, d, e, f, renamed, g=None, h=None, optional=None):
            return [1]

        with patch.object(self.lm, "generate_stage", compatible):
            check(self.clip)
        for incompatible in (lambda a, b: None, lambda a, b, c, d, e, f, g, h, i, j: None):
            with (
                patch.object(self.lm, "generate_stage", incompatible),
                self.assertRaisesRegex(RuntimeError, "Incompatible"),
            ):
                check(self.clip)

    def test_failures_and_reuse(self):
        base = self.clip
        original, _ = Music.execute(base, "ordinary", "", 0.12, 8)
        ref, _ = pack.AceMusicReferenceClip().prepare(base, self.vae, **self.settings())
        self.assertIsNot(ref.tokenizer, base.tokenizer)
        self.assertIsNot(ref.cond_stage_model, base.cond_stage_model)
        with self.assertRaisesRegex(ValueError, "original checkpoint"):
            pack.AceMusicReferenceClip().prepare(ref, self.vae, **self.settings())
        with patch.object(fixture.flash.FlashLM, "generate_stage", side_effect=[[1], RuntimeError("injected error")]):
            with self.assertRaisesRegex(RuntimeError, "injected error"):
                Music.execute(ref, "caption", "new", 8, 8)
        with patch.object(ref.cond_stage_model, "_run_stage", return_value=[1]):
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                Music.execute(
                    ref, "caption", "new", 0.12, 8, plan_mode={"plan_mode": "use supplied plan", "plan": "bpm: 90"}
                )
        with patch.object(base.cond_stage_model, "_plan", lambda a, b: None):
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
