import io
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from stt_app.model_download import MODEL_REVISION
from stt_app.reporting import Reporter
from stt import load_model, probe_duration, run, transcribe_with_progress
from stt_app.export import sanitize_name


class AudioProbeTests(unittest.TestCase):
    @patch("stt.subprocess.run")
    def test_duration_comes_from_audio_stream_not_container(self, run):
        run.return_value.stdout = json.dumps({
            "streams": [{"duration": "2.0"}],
            "format": {"duration": "5.0"},
        })
        self.assertEqual(probe_duration(Path("lecture.mp4")), 2.0)
        self.assertIn("stream=duration,duration_ts,time_base",
                      run.call_args.args[0])

    @patch("stt.subprocess.run")
    def test_missing_audio_stream_is_rejected_even_with_container_duration(self, run):
        run.return_value.stdout = json.dumps({"streams": [], "format": {"duration": "5"}})
        with self.assertRaisesRegex(SystemExit, "не удалось прочитать аудио"):
            probe_duration(Path("video-only.mp4"))

    @patch("stt.subprocess.run")
    def test_duration_uses_ticks_when_stream_duration_is_unavailable(self, run):
        run.return_value.stdout = json.dumps({
            "streams": [{"duration": "N/A", "duration_ts": "96000",
                         "time_base": "1/48000"}],
        })
        self.assertEqual(probe_duration(Path("lecture.mkv")), 2.0)

    @patch("stt.subprocess.run")
    def test_unknown_audio_duration_does_not_use_video_container_duration(self, run):
        run.return_value.stdout = json.dumps({
            "streams": [{"duration": "N/A"}],
            "format": {"duration": "5"},
        })
        with self.assertRaisesRegex(SystemExit, "не удалось прочитать аудио"):
            probe_duration(Path("lecture.mkv"))

    @patch("stt.subprocess.run")
    def test_audio_packet_timestamps_fallback_when_stream_duration_missing(self, run):
        run.side_effect = [
            types.SimpleNamespace(stdout=json.dumps({
                "streams": [{"time_base": "1/1000"}],
                "format": {"duration": "120.0"},
            })),
            types.SimpleNamespace(stdout="2.000,0.020\n2.020,0.020\n9.980,0.020\n"),
        ]

        self.assertEqual(probe_duration(Path("lecture.mkv")), 8.0)
        self.assertIn("-show_packets", run.call_args.args[0])

    @patch("stt.subprocess.run")
    def test_packet_duration_fallback_rejects_empty_packet_list(self, run):
        run.side_effect = [
            types.SimpleNamespace(stdout=json.dumps({"streams": [{"time_base": "1/1000"}]})),
            types.SimpleNamespace(stdout=""),
        ]
        with self.assertRaisesRegex(SystemExit, "не удалось прочитать аудио"):
            probe_duration(Path("lecture.webm"))

    def test_cli_reports_missing_input_instead_of_crashing_on_timer(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.wav"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
                 str(missing)], capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("не найден", result.stdout + result.stderr)
        self.assertNotIn("NameError", result.stderr)

    def test_cli_rejects_non_positive_group_sec_before_work(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
             "missing.wav", "--group-sec", "0"],
            capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--group-sec должен быть положительным", result.stderr)
        self.assertNotIn("не найден", result.stdout + result.stderr)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "Requires FFmpeg and ffprobe")
    def test_matroska_and_webm_duration_fallback_tracks_audio_not_video(self):
        with tempfile.TemporaryDirectory() as directory:
            for container, extension in (("matroska", "mkv"), ("webm", "webm")):
                with self.subTest(container=container):
                    target = Path(directory) / f"sample.{extension}"
                    codec = "libvpx" if container == "webm" else "mpeg4"
                    subprocess.run([
                        "ffmpeg", "-v", "error", "-y",
                        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=3:r=10",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                        "-map", "0:v:0", "-map", "1:a:0", "-t", "3",
                        "-c:v", codec, "-c:a", "libopus" if container == "webm" else "libvorbis",
                        str(target),
                    ], check=True, capture_output=True, timeout=30)
                    self.assertAlmostEqual(probe_duration(target), 1.0, delta=0.2)


class ModelLoadingTests(unittest.TestCase):
    @patch("stt.prepare_model")
    def test_assets_prepared_before_offline_model_load(self, prepare):
        factory = Mock()

        def from_pretrained(*args, **kwargs):
            self.assertTrue(prepare.called)
            return Mock()

        factory.from_pretrained.side_effect = from_pretrained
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
            result = transcribe_with_progress(model, Path("audio"),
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
                transcribe_with_progress(FakeModel(), Path("audio"),
                                         "ru", False, Reporter(True, io.StringIO()))
        self.assertIs(module._segment_audio_file, original_segmenter)
        self.assertEqual(FakeNetwork._decode.__name__, "_decode")


class CliOrchestrationTests(unittest.TestCase):
    def test_run_is_defined_in_cli_orchestration_module(self):
        self.assertTrue(callable(run))

    def test_segmenter_is_restored_if_decode_hook_cannot_be_installed(self):
        module = types.ModuleType("fake_readonly_decode_module")
        original_segmenter = lambda *a, **k: ([], [])
        module._segment_audio_file = original_segmenter
        sys.modules[module.__name__] = module

        class ReadOnlyNetwork:
            __module__ = module.__name__

            @property
            def _decode(self):
                return lambda *_args, **_kwargs: []

        class FakeModel:
            __module__ = module.__name__

            def __init__(self):
                self.model = ReadOnlyNetwork()

            def transcribe_longform(self, *_args, **_kwargs):
                return None

        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaises(AttributeError):
                transcribe_with_progress(FakeModel(), Path("audio"), "ru", False,
                                         Reporter(True, io.StringIO()))
        self.assertIs(module._segment_audio_file, original_segmenter)


class SanitizeNameTests(unittest.TestCase):
    def test_long_names_are_stable_and_short_enough(self):
        name = "Ж" * 180 + ".wav"
        first = sanitize_name(name)
        self.assertEqual(first, sanitize_name(name))
        self.assertLessEqual(len(first.encode("utf-8")), 180)

    def test_windows_reserved_names_get_a_prefix(self):
        self.assertEqual(sanitize_name("CON.txt"), "_CON.txt")
        self.assertEqual(sanitize_name("nul"), "_nul")
