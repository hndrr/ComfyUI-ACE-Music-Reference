"""CPU checks for the ComfyUI ACE Music reference node and its workflow."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np


PACK = Path(__file__).resolve().parents[1]


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("ace_ref_test", PACK / "__init__.py")
        pack = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: pack}):
            spec.loader.exec_module(pack)
        cls.pack = pack
        cls.nodes = pack.ace_music_reference.nodes

    def test_saved_workflow_inputs(self):
        cls = self.pack.NODE_CLASS_MAPPINGS["AceMusicReference"]
        schema = cls.INPUT_TYPES()
        # ComfyUI restores saved widget values by position.
        self.assertEqual(list(schema["required"]), [
            "model", "clip", "vae", "caption", "lyrics", "duration", "seed",
            "voice_lyrics", "voice_start", "voice_end", "style_start", "style_end", "style_mode",
        ])
        self.assertEqual(list(schema["optional"]), ["voice_audio", "style_audio"])
        self.assertEqual(cls.RETURN_TYPES, ("LATENT", "STRING"))
        self.assertEqual(cls.RETURN_NAMES, ("song", "reference_ranges"))

    def test_missing_inputs(self):
        cls = self.pack.NODE_CLASS_MAPPINGS["AceMusicReference"]
        linked = dict(model=None, clip=None, vae=None, voice_audio=None, style_audio=None)
        values = dict(caption="pop", lyrics="new lyrics", duration=120, seed=7, voice_lyrics="",
                      voice_start=-1, voice_end=-1, style_start=-1, style_end=-1, style_mode="turn")
        with self.assertRaisesRegex(ValueError, "Connect"):
            cls().generate(**linked, **values)
        linked["voice_audio"] = object()
        with (patch.object(self.nodes, "select", return_value=(None, 1.16, 9.24)),
              self.assertLogs(level="INFO") as log,
              self.assertRaisesRegex(ValueError, "voice_lyrics") as error):
            cls().generate(**linked, **values)
        self.assertIn("voice: 1.16–9.24 s", str(error.exception))
        self.assertIn("voice: 1.16–9.24 s", log.output[0])

    def test_saved_workflow_rejects_invalid_text_before_loading_models(self):
        with (patch.object(self.nodes, "select", return_value=(None, 1.16, 9.24)),
              patch.object(self.nodes, "check_clip") as check):
            for lyrics, transcript, error in (("[Verse]", "words", "voice: 1.16"),
                                                ("new", "", "voice: 1.16"),
                                                ("x" * 4100, "words", "4096")):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    self.pack.AceMusicReference().generate(
                        None, None, None, "pop", lyrics, 600, 7, transcript, -1, -1, -1, -1, "slot",
                        voice_audio=object())
            check.assert_not_called()

    def assert_reference_inputs(self, node, cls):
        schema = cls.INPUT_TYPES()
        inputs = {**schema["required"], **schema.get("optional", {})}
        for socket in node["inputs"]:
            self.assertIn(socket["name"], inputs)
            self.assertEqual(socket["type"], inputs.pop(socket["name"])[0])

        # The remaining inputs are widgets, stored in declaration order.
        self.assertEqual(len(node["widgets_values"]), len(inputs))
        values = dict(zip(inputs, node["widgets_values"], strict=True))
        self.assertEqual(values, {
            "voice_lyrics": "I open the window\nAnd let the morning in",
            "voice_start": 1, "voice_end": 9, "style_start": 6, "style_end": 24,
            "style_mode": "turn",
        } if node["type"] == "AceMusicReferenceClip" else {})
        for name, value in values.items():
            kind = inputs[name][0]
            if isinstance(kind, list):
                self.assertIn(value, kind)
            elif kind == "FLOAT":
                self.assertIn(type(value), (int, float))
                self.assertGreaterEqual(value, inputs[name][1]["min"])
            else:
                self.assertEqual(kind, "STRING")
                self.assertIsInstance(value, str)

    def test_three_node_workflow(self):
        graph = json.loads((PACK / "example_workflows" / "voice-style-3node.json").read_text())
        nodes = {node["id"]: node for node in graph["nodes"]}
        by_type = {node["type"]: node for node in nodes.values()}
        connections = []
        for link, src, out, dst, slot, kind in graph["links"]:
            source, target = nodes[src]["outputs"][out], nodes[dst]["inputs"][slot]
            self.assertIn(link, source["links"])
            self.assertEqual(target["link"], link)
            self.assertEqual(source["type"], kind)
            self.assertIn(target["type"], (kind, "*"))
            source_name = nodes[src]["type"]
            if source_name == "LoadAudio":
                source_name = f"LoadAudio({nodes[src]['widgets_values'][0]})"
            connections.append((source_name, source["name"], nodes[dst]["type"], target["name"]))
        self.assertCountEqual(connections, [
            ("CheckpointLoaderSimple", "CLIP", "AceMusicReferenceClip", "clip"),
            ("CheckpointLoaderSimple", "VAE", "AceMusicReferenceClip", "vae"),
            ("LoadAudio(vocals.wav)", "AUDIO", "AceMusicReferenceClip", "voice_audio"),
            ("LoadAudio(style.wav)", "AUDIO", "AceMusicReferenceClip", "style_audio"),
            ("AceMusicReferenceClip", "reference_ranges", "PreviewAny", "source"),
            ("AceMusicReferenceClip", "clip", "TextEncodeAceMusicFlash", "clip"),
            ("TextEncodeAceMusicFlash", "CONDITIONING", "AceMusicReferenceLatent", "conditioning"),
            ("CheckpointLoaderSimple", "MODEL", "KSampler", "model"),
            ("TextEncodeAceMusicFlash", "CONDITIONING", "KSampler", "positive"),
            ("TextEncodeAceMusicFlash", "CONDITIONING", "KSampler", "negative"),
            ("AceMusicReferenceLatent", "LATENT", "KSampler", "latent_image"),
            ("KSampler", "LATENT", "AceMusicReferenceTrim", "samples"),
            ("AceMusicReferenceTrim", "song", "VAEDecodeAudio", "samples"),
            ("CheckpointLoaderSimple", "VAE", "VAEDecodeAudio", "vae"),
            ("VAEDecodeAudio", "AUDIO", "SaveAudioAdvanced", "audio"),
        ])
        # Bypassing Trim would leave the reference at the start of the song.
        self.assertEqual(by_type["AceMusicReferenceTrim"]["mode"], 0)
        for name in ("AceMusicReferenceClip", "AceMusicReferenceLatent", "AceMusicReferenceTrim"):
            cls = self.pack.NODE_CLASS_MAPPINGS[name]
            self.assert_reference_inputs(by_type[name], cls)
            self.assertEqual([o["type"] for o in by_type[name]["outputs"]], list(cls.RETURN_TYPES))
            voice = name == "AceMusicReferenceClip"
            self.assertIn("https://acemusic.ai", cls.DESCRIPTION)
            self.assertEqual("consent" in cls.DESCRIPTION, voice)
            for path in (name + ".md", name + "/ja.md"):
                help_text = (PACK / "web/docs" / path).read_text()
                self.assertIn("https://acemusic.ai", help_text)
                self.assertEqual("LICENSE#L236" in help_text, voice)
        music = by_type["TextEncodeAceMusicFlash"]
        self.assertEqual(music["widgets_values"][4:7], ["fixed", True, "generate"])
        self.assertEqual(by_type["KSampler"]["widgets_values"],
                         [music["widgets_values"][3], "fixed", 15, 1, "ab3", "simple", 1])
        self.assertEqual(len(music["outputs"][0]["links"]), 3)
        self.assertNotIn("AceMusicReference", by_type)

    def test_score_preserves_other_plan_fields(self):
        follow = self.pack.ace_music_reference.reference.plan_following_score
        plan = ("<think>\ncaption: |-\n  A ballad\n  bpm: slow\nbpm: 88 # initial\n"
                "keyscale: C major\ntimesignature: 4\nduration: 30\nlanguage: en\n</think>")
        for score in ("", "X:1\nK:Ddor\nM:C\nQ:fast", "Q:1/0=99\nM:3/0"):
            self.assertEqual(follow(plan, score, "")[0], plan)
        updated, meta = follow(plan, "Q:92.5\nK:Abmaj", "")
        self.assertEqual(updated, plan.replace("88", "92.5").replace("C major", "A♭ major"))
        self.assertEqual(meta["caption"], "A ballad\nbpm: slow")
        self.assertEqual(follow(plan, "Q:120\nK:Am\nM:6/8", plan)[0], plan)

    def test_plan_kept_if_edit_would_break_yaml(self):
        follow = self.pack.ace_music_reference.reference.plan_following_score
        for text in ("<think>\n</think>", "<think>\n# comment\n</think>"):
            self.assertEqual(follow(text, "K:G", text), (text, None))
        plan = "<think>\nkeyscale: &key C major\ncaption: *key\nbpm: 90\n</think>"
        updated, meta = follow(plan, "Q:86\nK:G", "")
        self.assertEqual(updated, plan)
        self.assertEqual(meta, {"keyscale": "C major", "caption": "C major", "bpm": 90})

    def test_only_initial_abc_header_sets_the_plan(self):
        read = self.pack.ace_music_reference.reference.score_metas
        for score, expected in (
            ("M:4/4\nK:C\nz|\nQ:1/4=60", {"timesignature": "4", "keyscale": "C major"}),
            ("M:C\nK:C\nz|\nM:3/4", {"keyscale": "C major"}),
            ("K:Ddor\nz|\nK:F", {}),
            ("X:1\r\n% comment\r\nQ:86\r\nK:\r\nM:3/4\r\nK:F", {"bpm": 86}),
            ("M:6/8\nz|\nQ:60\nK:G", {"timesignature": "6"}),
        ):
            with self.subTest(score=score):
                self.assertEqual(read(score), expected)

    def test_unusable_tempo_leaves_plan_bpm_intact(self):
        follow = self.pack.ace_music_reference.reference.plan_following_score
        plan = "<think>\ncaption: test\nbpm: 112\n</think>"
        for tempo in ("0", "1/4=0", "1/4=0.0", "1/100=1", "9" * 400, "9" * 400 + "/4=1", "9" * 4500 + "/4=1"):
            with self.subTest(tempo=tempo[:12], length=len(tempo)):
                updated, meta = follow(plan, f"Q:{tempo}\nK:G\nz|", "")
                self.assertIn("bpm: 112\n", updated)
                self.assertEqual(meta["bpm"], 112)
                self.assertEqual(meta["keyscale"], "G major")

    def test_plan_limit_and_range_output(self):
        reference = self.pack.ace_music_reference.reference
        plan = Mock(return_value=("plan", {}))
        clip = SimpleNamespace(
            clone=SimpleNamespace,
            tokenizer=SimpleNamespace(tokenize_with_weights=lambda text, ids, **kw: dict(
                kw, chat="prompt", tokenizer=None, sampling={}, loop_depth=2, plan="", abc="", use_abc=True)),
            cond_stage_model=SimpleNamespace(_plan=plan, _run_stage=Mock(), generate=Mock(), encode_token_weights=Mock()),
        )
        codes = np.zeros(526, dtype=np.int64)
        refs = {"voice": (np.zeros((526, 128)), codes)}
        with patch.dict(sys.modules, {"torch": Mock()}):
            prepared = reference.attach(clip, refs, "voice words", "slot", "", 0)
        tokens = prepared.tokenizer.tokenize_with_weights("test", lyrics="new words", duration=600)
        prepared.cond_stage_model._plan(tokens)
        self.assertEqual(plan.call_args.args[0]["duration"], 600)
        self.assertEqual(tokens["duration"], 600)
        self.assertEqual(tokens["lyrics"], "new words")

        modules = {"ace_ref_test.ace_music_reference.tokenizer": SimpleNamespace(
            encode_references=Mock(return_value={"voice": (None, MagicMock()), "style": (None, MagicMock())}))}
        with (patch.dict(sys.modules, modules), patch.object(self.nodes, "check_clip"),
              patch.object(self.nodes, "attach"),
              patch.object(self.nodes, "select", side_effect=[(None, 4, 24), (None, 1.16, 21.16)])):
            _, ranges = self.pack.AceMusicReferenceClip().prepare(
                clip, None, "old words", -1, -1, 1.16, -1, "slot", voice_audio=object(), style_audio=object())
        self.assertEqual(ranges, "voice: 4.00–24.00 s\nstyle: 1.16–21.16 s")

    def test_invalid_inputs_and_changed_prompt_fail_closed(self):
        ref = self.pack.ace_music_reference.reference
        self.assertEqual(ref.prompt_lyrics("pop", "new", "old", ""), "[Verse]\nold\n\nnew")
        self.assertEqual(ref.prompt_lyrics("pop", "", None, ""), "")
        for caption, lyrics, words, error in (
            (" ", "new", "old", "caption"), ("pop", "[Verse]", "old", "1.16"),
            ("pop", "a" * 4096, None, "4096"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                ref.prompt_lyrics(caption, lyrics, words, "voice: 1.16–4.20 s")
        for mode in ("slot", "turn", "both"):
            with self.assertRaisesRegex(RuntimeError, "prompt format"):
                ref.style_prompt(None, "changed", None, mode)

    def test_latent_rejects_plain_or_inconsistent_inputs(self):
        latent = self.pack.AceMusicReferenceLatent()
        trim = self.pack.AceMusicReferenceTrim()
        key = self.pack.ace_music_reference.reference.PREFIX
        with patch.dict(sys.modules, {"torch": Mock()}):
            for extra in ({}, {key: np.zeros((4, 128))}, {key: np.zeros((4, 128)), "audio_codes": np.zeros((1, 4))}):
                with self.assertRaises(ValueError):
                    latent.prepare([[None, extra]])
        for sampled in ({}, {key: (4, 8), "samples": np.zeros((1, 128, 7))}):
            with self.assertRaises(ValueError):
                trim.trim(sampled)

    def test_auto_passage_and_fixed_start(self):
        passage = self.pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        audio = np.zeros((24 * rate, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "silent"):
            passage.window(audio, "style")
        audio[4 * rate:] = 0.25
        self.assertEqual(passage.window(audio, "style"), (4 * rate, 24 * rate))
        self.assertEqual(passage.window(audio, "voice", 8), (8 * rate, 24 * rate))
        with self.assertRaisesRegex(ValueError, "at least 3 seconds"):
            passage.window(audio, "style", 22)

    def test_early_voice_survives_trailing_silence(self):
        passage = self.pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        audio = np.zeros((24 * rate, 2), dtype=np.float32)
        for seconds in (2, 2.9):
            audio[:round(seconds * rate)] = 0.25
            with self.subTest(seconds=seconds):
                self.assertEqual(passage.window(audio, "voice"), (0, round(3.04 * rate)))

    def test_selected_times_and_duration_boundaries(self):
        # NumPy-backed stereo AUDIO at the native rate. No resampling or model weights.
        class Wave(np.ndarray):
            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def expand(self, channels, length):
                return self

            def numpy(self):
                return np.asarray(self)

        torch = SimpleNamespace(from_numpy=np.asarray)
        self.enterContext(patch.dict(sys.modules, {"torch": torch, "torchaudio": Mock()}))
        passage = self.pack.ace_music_reference.passage
        rate = passage.SAMPLE_RATE
        wave = np.full((1, 2, 34 * rate), 0.25, dtype=np.float32).view(Wave)
        audio = {"waveform": wave, "sample_rate": rate}
        for start, end, expected_end in ((1.1, 4.1, 4.06), (12.02, 32.02, 32.02), (1.16, -1, 21.16)):
            with self.subTest(start=start, end=end):
                selected, first, last = passage.select(audio, "style", start, end)
                self.assertEqual(first, start)
                self.assertAlmostEqual(last, expected_end)
                self.assertEqual(selected.shape[1], round((last - first) * rate) +
                                 passage.SILENCE_FRAMES * passage.SAMPLES_PER_FRAME)
        for start in (-0.005, -0.5):
            for end in (-1, 4):
                with self.assertRaisesRegex(ValueError, "style_start"):
                    passage.select(audio, "style", start, end)
        for end in (2.99, 20.01):
            with self.assertRaisesRegex(ValueError, "3–20"):
                passage.select(audio, "style", 0, end)


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        models = Path(self.enterContext(TemporaryDirectory()))
        root = models / "ace_music_v1_flash/audio-encoder"
        self.paths = [root / name for name in ("ms2/ms2_latent_encoder.safetensors",
                                               "tokenizer/flash-audiotok-lm-lora.safetensors",
                                               "tokenizer/flash-audiotok-lm-projector.safetensors")]
        modules = {name: MagicMock() for name in (
            "torch", "torch.nn", "comfy", "comfy.model_management", "comfy.model_prefetch", "comfy.ops",
            "comfy.ldm.modules.attention", "comfy.text_encoders.ace_music_flash", "comfy.text_encoders.llama",
            "comfy.utils", "comfy.weight_adapter", "comfy.weight_adapter.lora", "ace_ref_test.ace_music_reference.ms2",
        )}
        modules["folder_paths"] = SimpleNamespace(models_dir=models)

        class StubLoRA:
            def __init__(self, loaded_keys, weights):
                pass

            def h(self, x, base_out):
                return 0

        modules["comfy.weight_adapter.lora"].LoRAAdapter = StubLoRA
        spec = importlib.util.spec_from_file_location("ace_ref_test.ace_music_reference.tokenizer", PACK / "ace_music_reference" / "tokenizer.py")
        self.tokenizer = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.tokenizer)

    def test_missing_weights_are_reported_together_before_loading(self):
        for path in self.paths:
            with self.assertRaises(FileNotFoundError) as error:
                self.tokenizer.encode_references(None, None, {})
            self.assertEqual(str(error.exception).splitlines()[1:], [str(p) for p in self.paths if not p.exists()])
            self.tokenizer.load_torch_file.assert_not_called()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def test_shared_clip_restored_before_reload_even_if_injection_is_partial(self):
        for path in self.paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        tokenizer = self.tokenizer
        manager = tokenizer.BypassInjectionManager.return_value
        manager.get_hook_count.return_value = 150
        weights = {f"{i}/{key}": object() for i in range(150) for key in ("A", "B")}
        for failure in ("inject", "tokenize", "skipped", None):
            with self.subTest(failure=failure):
                tokenizer.load_torch_file.side_effect = [{"subspace": np.zeros((1, 1))}, weights, {}]
                clip = Mock()
                adapted = clip.clone.return_value
                adapted.cond_stage_model = clip.cond_stage_model
                adapted.patcher.is_injected = False
                layers = clip.cond_stage_model.layers = [SimpleNamespace(forward=object()) for _ in range(150)]
                original = [layer.forward for layer in layers]
                adapters = []
                manager.add_adapter.side_effect = lambda name, adapter: adapters.append(adapter)

                def inject():
                    for index, layer in enumerate(adapted.cond_stage_model.layers):
                        if index == 80 and failure == "inject":
                            raise MemoryError("partial injection")
                        layer.forward = adapters[index].h
                    adapted.patcher.is_injected = True

                def tokenize(*args):
                    if failure == "tokenize":
                        raise RuntimeError("tokenization")
                    active = layers[:-1] if failure == "skipped" else layers
                    for layer in active:
                        layer.forward(None, None)

                def eject(patcher):
                    self.assertIs(patcher, adapted.patcher)
                    for layer, forward in zip(layers, original):
                        layer.forward = forward

                adapted.load_model.side_effect = inject
                manager.create_injections.return_value = [SimpleNamespace(eject=eject)]
                clip.load_model.side_effect = lambda: self.assertEqual([layer.forward for layer in layers], original)
                tokenizer.tokenize = Mock(side_effect=tokenize)
                args = clip, Mock(), {"voice": (MagicMock(), "words")}
                if failure == "inject":
                    with self.assertRaisesRegex(MemoryError, "partial injection"):
                        tokenizer.encode_references(*args)
                elif failure:
                    message = "tokenization" if failure == "tokenize" else "149 of 150 LoRA adapters"
                    with self.assertRaisesRegex(RuntimeError, message):
                        tokenizer.encode_references(*args)
                else:
                    self.assertIn("voice", tokenizer.encode_references(*args))
                self.assertEqual(tokenizer.tokenize.call_count, 0 if failure == "inject" else 1)
                clip.load_model.assert_called_once_with()
                self.assertEqual([layer.forward for layer in layers], original)
