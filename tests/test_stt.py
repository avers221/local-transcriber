import io
import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

from model_download import MODEL_REVISION
from reporting import Reporter
from stt import load_model, transcribe_with_progress


class ModelLoadingTests(unittest.TestCase):
    @patch("stt.prepare_model")
    def test_assets_prepared_before_offline_model_load(self, prepare):
        factory = Mock()
        factory.from_pretrained.side_effect = lambda *a, **kw: (
            self.assertTrue(prepare.called) or Mock())
        load_model(factory, Reporter(True, io.StringIO()), device="cpu")
        options = factory.from_pretrained.call_args.kwargs
        self.assertTrue(options["local_files_only"])
        self.assertEqual(options["revision"], MODEL_REVISION)
        self.assertEqual(options["code_revision"], MODEL_REVISION)

    @patch("stt.prepare_model")
    def test_model_errors_do_not_trigger_a_second_network_load(self, prepare):
        for error in (OSError("Corrupt weights"), RuntimeError("Out of memory")):
            with self.subTest(error=error):
                factory = Mock()
                factory.from_pretrained.side_effect = error
                with self.assertRaises(type(error)):
                    load_model(factory, Reporter(True, io.StringIO()))
                self.assertEqual(factory.from_pretrained.call_count, 1)


class ModelProgressTests(unittest.TestCase):
    def test_segment_count_and_completed_batches_are_reported_and_hook_removed(self):
        module = types.ModuleType("fake_model_module")
        def original_segmenter(*args, **kwargs):
            return ([types.SimpleNamespace(numel=lambda: 16000) for _ in range(4)],
                    [(0, 1)] * 4)

        module._segment_audio_file = original_segmenter
        sys.modules[module.__name__] = module

        class FakeModel:
            __module__ = module.__name__

            def __init__(self):
                self.model = FakeNetwork()

            def transcribe_longform(self, *_args, **_kwargs):
                segments, _ = module._segment_audio_file("audio")
                for _ in range(2):
                    self.model._decode(types.SimpleNamespace(shape=(2,)), None,
                                       types.SimpleNamespace(sum=lambda: types.SimpleNamespace(
                                           item=lambda: 32000)))
                return segments

        class FakeNetwork:
            __module__ = module.__name__

            def _decode(self, *_args, **_kwargs):
                return []

        model = FakeModel()
        reporter_stream = io.StringIO()
        with patch.dict(sys.modules, {module.__name__: module}):
            result = transcribe_with_progress(model, __import__("pathlib").Path("audio"),
                                               "ru", False, Reporter(True, reporter_stream))
        self.assertEqual(len(result), 4)
        self.assertEqual(module._segment_audio_file, original_segmenter)
        self.assertEqual(model.model._decode.__func__, FakeNetwork._decode)
        events = [json.loads(line) for line in reporter_stream.getvalue().splitlines()]
        self.assertEqual(events[0]["event"], "inference_total")
        self.assertEqual(events[0]["total_segments"], 4)
        self.assertEqual([event["processed_segments"] for event in events[1:]], [2, 4])
        self.assertIn("inference_elapsed_sec", events[1])

    def test_hook_and_segmenter_restore_when_inference_raises(self):
        module = types.ModuleType("fake_failing_model_module")
        original_segmenter = lambda *a, **k: ([], [])
        module._segment_audio_file = original_segmenter
        sys.modules[module.__name__] = module

        class FakeNetwork:
            __module__ = module.__name__

            def _decode(self, *_args, **_kwargs):
                raise ValueError("recognition failed")

        class FakeModel:
            __module__ = module.__name__

            def __init__(self):
                self.model = FakeNetwork()

            def transcribe_longform(self, *_args, **_kwargs):
                module._segment_audio_file("audio")
                self.model._decode(None, None, None)

        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaisesRegex(ValueError, "recognition failed"):
                transcribe_with_progress(FakeModel(), __import__("pathlib").Path("audio"),
                                         "ru", False, Reporter(True, io.StringIO()))
        self.assertIs(module._segment_audio_file, original_segmenter)
        self.assertEqual(FakeNetwork._decode.__name__, "_decode")
