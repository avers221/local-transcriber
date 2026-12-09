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

import stt
from huggingface_hub.errors import LocalEntryNotFoundError
from models import gigaam, registry, whisper
from models.model_download import MODEL_REVISION
from core.errors import (
    AppError, AUDIO_READ_FAILED, ERROR_MESSAGES, INPUT_NOT_FOUND,
    MEDIA_TOOLS_MISSING, NO_AUDIO_STREAM,
    UNEXPECTED_ERROR,
)
from core.reporting import Reporter
from core.messages import CLI_MESSAGES
from stt import load_model, probe_duration, run, transcribe, transcribe_with_progress
from core.export import sanitize_name, segments_to_dicts


class AudioProbeTests(unittest.TestCase):
    @patch("stt.subprocess.run", side_effect=FileNotFoundError)
    def test_missing_ffprobe_has_a_specific_error_code(self, _run):
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("lecture.wav"))
        self.assertEqual(raised.exception.code, MEDIA_TOOLS_MISSING)

    @patch("stt.subprocess.run")
    def test_missing_audio_stream_has_a_specific_error_code(self, run):
        run.return_value.stdout = json.dumps({"streams": []})
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("video-only.mp4"))
        self.assertEqual(raised.exception.code, NO_AUDIO_STREAM)

    @patch("stt.subprocess.run", side_effect=subprocess.CalledProcessError(1, "ffprobe"))
    def test_unreadable_audio_has_a_specific_error_code(self, _run):
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("broken.wav"))
        self.assertEqual(raised.exception.code, AUDIO_READ_FAILED)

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
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("video-only.mp4"))
        self.assertEqual(raised.exception.code, NO_AUDIO_STREAM)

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
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("lecture.mkv"))
        self.assertEqual(raised.exception.code, AUDIO_READ_FAILED)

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
        with self.assertRaises(AppError) as raised:
            probe_duration(Path("lecture.webm"))
        self.assertEqual(raised.exception.code, AUDIO_READ_FAILED)

    def test_cli_reports_missing_input_instead_of_crashing_on_timer(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.wav"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
                 str(missing)], capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(ERROR_MESSAGES[INPUT_NOT_FOUND].format(path=missing.resolve()),
                      result.stdout + result.stderr)
        self.assertNotIn("NameError", result.stderr)

    def test_cli_reports_stable_code_for_missing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.wav"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
                 str(missing), "--events"], capture_output=True, text=True,
                timeout=15)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        error = next(event for event in events if event["event"] == "error")
        self.assertEqual(error.get("code"), "input_not_found")

    def test_cli_reports_stable_code_for_invalid_input_type(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "notes.json"
            source.write_text("{}", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
                 str(source), "--events"], capture_output=True, text=True,
                timeout=15)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        error = next(event for event in events if event["event"] == "error")
        self.assertEqual(error.get("code"), "invalid_input_type")

    def test_cli_rejects_non_positive_group_sec_before_work(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "stt.py"),
             "missing.wav", "--group-sec", "0"],
            capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(CLI_MESSAGES["invalid_group_sec"], result.stderr)
        self.assertNotIn(ERROR_MESSAGES[INPUT_NOT_FOUND].split("{path}")[0],
                         result.stdout + result.stderr)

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
    def test_missing_ffmpeg_on_model_audio_decode_has_media_tools_code(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            source.touch()
            self._assert_missing_ffmpeg_has_code(source)

    def _assert_missing_ffmpeg_has_code(self, source):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                           OutOfMemoryError=RuntimeError)
        transformers = types.ModuleType("transformers")
        transformers.AutoModel = object()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch("stt.load_model", return_value=object()), \
             patch("stt.transcribe_with_progress", side_effect=FileNotFoundError("ffmpeg")), \
             patch("shutil.which", return_value=None):
            with self.assertRaises(AppError) as raised:
                transcribe(source, "ru", "cpu", False, False, 1.0,
                           Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, MEDIA_TOOLS_MISSING)

    def test_inference_file_not_found_with_ffmpeg_available_is_audio_read_error(self):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                           OutOfMemoryError=RuntimeError)
        transformers = types.ModuleType("transformers")
        transformers.AutoModel = object()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch("stt.load_model", return_value=object()), \
             patch("stt.transcribe_with_progress", side_effect=FileNotFoundError), \
             patch("shutil.which", return_value="ffmpeg"):
            with self.assertRaises(AppError) as raised:
                transcribe(Path("audio.wav"), "ru", "cpu", False, False, 1.0,
                           Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, AUDIO_READ_FAILED)

    def test_cuda_out_of_memory_during_inference_has_typed_error_code(self):
        class CudaOutOfMemory(RuntimeError):
            pass

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True,
                                           OutOfMemoryError=CudaOutOfMemory)
        transformers = types.ModuleType("transformers")
        transformers.AutoModel = object()
        error = CudaOutOfMemory("allocation failed")
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch("stt.load_model", return_value=object()), \
             patch("stt.transcribe_with_progress", side_effect=error):
            with self.assertRaises(AppError) as raised:
                transcribe(Path("audio.wav"), "ru", "cuda", True, False, 1.0,
                           Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, "gpu_out_of_memory")
        self.assertIs(raised.exception.__cause__, error)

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

    def test_no_speech_warning_has_a_stable_code(self):
        stream = io.StringIO()
        report = Reporter(True, stream)
        with patch("stt.probe_duration", return_value=1.0), \
             patch("stt.transcribe", return_value=([], [], "cpu")), \
             patch("stt.output_paths_for", return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs"):
            args = types.SimpleNamespace(
                input=Path("input.wav"), language="ru", device="cpu", words=False,
                no_raw=False, group_sec=120,
            )
            with patch.object(Path, "is_file", return_value=True):
                run(args, report)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        warning = next(event for event in events if event["event"] == "warning")
        self.assertEqual(warning.get("code"), "no_speech")

    def test_run_refuses_a_recording_that_cannot_fit_into_ram(self):
        # 1,000,000 s of audio: ~220 GB by Whisper's measured estimate,
        # more than any machine can have free. The refusal must come
        # before the model is even loaded.
        args = types.SimpleNamespace(
            input=Path("input.wav"), language="en", device="cpu", words=False,
            no_raw=False, group_sec=120,
        )
        with patch("stt.probe_duration", return_value=1_000_000.0), \
             patch("stt.transcribe", return_value=([], [], "cpu")) as recognize, \
             patch("stt.output_paths_for",
                   return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs"), \
             patch.object(Path, "is_file", return_value=True):
            with self.assertRaises(AppError) as raised:
                run(args, Reporter(True, io.StringIO()), spec=whisper)
        self.assertEqual(raised.exception.code, "insufficient_memory")
        recognize.assert_not_called()

    def test_gigaam_run_also_refuses_a_recording_that_cannot_fit_into_ram(self):
        # Same refusal for the default backend: it estimates its own peak
        # (weights plus the decoded waveform).
        args = types.SimpleNamespace(
            input=Path("input.wav"), language="ru", device="cpu", words=False,
            no_raw=False, group_sec=120,
        )
        with patch("stt.probe_duration", return_value=1_000_000.0), \
             patch("stt.transcribe", return_value=([], [], "cpu")) as recognize, \
             patch("stt.output_paths_for",
                   return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs"), \
             patch.object(Path, "is_file", return_value=True):
            with self.assertRaises(AppError) as raised:
                run(args, Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, "insufficient_memory")
        recognize.assert_not_called()

    def test_run_starts_normally_when_memory_is_sufficient(self):
        # Guard: the pre-flight check must never block a run that fits.
        args = types.SimpleNamespace(
            input=Path("input.wav"), language="en", device="cpu", words=False,
            no_raw=False, group_sec=120,
        )
        with patch("stt.probe_duration", return_value=1.0), \
             patch("stt.available_bytes", return_value=64 * 1024 ** 3), \
             patch("stt.transcribe", return_value=([], [], "cpu")) as recognize, \
             patch("stt.output_paths_for",
                   return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs"), \
             patch.object(Path, "is_file", return_value=True):
            run(args, Reporter(True, io.StringIO()), spec=whisper)
        recognize.assert_called_once()

    def test_run_skips_the_memory_check_when_the_platform_has_no_probe(self):
        # Guard: no free-memory number means trying, not refusing.
        args = types.SimpleNamespace(
            input=Path("input.wav"), language="en", device="cpu", words=False,
            no_raw=False, group_sec=120,
        )
        with patch("stt.probe_duration", return_value=1_000_000.0), \
             patch("stt.available_bytes", return_value=None), \
             patch("stt.transcribe", return_value=([], [], "cpu")) as recognize, \
             patch("stt.output_paths_for",
                   return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs"), \
             patch.object(Path, "is_file", return_value=True):
            run(args, Reporter(True, io.StringIO()), spec=whisper)
        recognize.assert_called_once()

    def test_unexpected_cli_failure_has_generic_code_and_keeps_traceback_on_stderr(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        args = types.SimpleNamespace(group_sec=120, events=True)
        with patch("sys.stdout", stdout), patch("sys.stderr", stderr), \
             patch("stt.run", side_effect=ValueError("private detail")), \
             patch("stt.argparse.ArgumentParser.parse_args", return_value=args), \
             patch("stt.traceback.print_exc", side_effect=lambda file: file.write("traceback\n")):
            with self.assertRaises(SystemExit) as raised:
                from stt import main
                main()
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(raised.exception.code, 1)
        error = next(event for event in events if event["event"] == "error")
        self.assertEqual(error.get("code"), UNEXPECTED_ERROR)
        self.assertNotIn("private detail", error["message"])
        self.assertIn("traceback", stderr.getvalue())

    def test_output_permission_error_has_specific_code(self):
        args = types.SimpleNamespace(
            input=Path("input.wav"), language="ru", device="cpu", words=False,
            no_raw=False, group_sec=120,
        )
        with patch("stt.probe_duration", return_value=1.0), \
             patch("stt.transcribe", return_value=([], [], "cpu")), \
             patch("stt.output_paths_for", return_value=(Path("out.json"), Path("out.md"))), \
             patch("stt.save_outputs", side_effect=PermissionError("denied")), \
             patch.object(Path, "is_file", return_value=True):
            with self.assertRaises(AppError) as raised:
                run(args, Reporter(True, io.StringIO()))
        from core.errors import OUTPUT_PERMISSION_DENIED
        self.assertEqual(raised.exception.code, OUTPUT_PERMISSION_DENIED)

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


class ModelFlagTests(unittest.TestCase):
    def test_model_flag_is_parsed_from_the_registry(self):
        ghost = types.SimpleNamespace(NAME="ghost", is_available=lambda: False)
        with patch.object(registry, "BACKENDS", (gigaam, ghost)):
            parser = stt.build_parser()
            self.assertEqual(parser.parse_args(["lecture.wav"]).model, "gigaam")
            self.assertEqual(
                parser.parse_args(["lecture.wav", "--model", "ghost"]).model,
                "ghost")
            with patch("sys.stderr", io.StringIO()), \
                    self.assertRaises(SystemExit):
                parser.parse_args(["lecture.wav", "--model", "missing"])

    def test_cli_description_does_not_name_a_single_model(self):
        # The parser is shared by every backend; its description must not
        # advertise one of them.
        description = stt.build_parser().description
        self.assertEqual(description, "Транскрибация аудио/видео в JSON и Markdown")

    def test_model_without_local_assets_is_refused_with_a_stable_code(self):
        ghost = types.SimpleNamespace(NAME="ghost", is_available=lambda: False)
        with patch.object(registry, "BACKENDS", (gigaam, ghost)):
            with self.assertRaises(AppError) as raised:
                stt.require_available_model("ghost")
        self.assertEqual(raised.exception.code, "model_unavailable")
        self.assertIn("ghost", str(raised.exception))


class FetchModelTests(unittest.TestCase):
    def test_fetch_model_prepares_the_registered_spec_and_reports_progress(self):
        stream = io.StringIO()

        def cached_or_missing(**kwargs):
            if kwargs.get("local_files_only") and \
                    kwargs["filename"] == "vad.safetensors":
                raise LocalEntryNotFoundError("Missing")
            return "cached"

        args = stt.build_parser().parse_args(["--fetch-model", "gigaam"])
        self.assertIsNone(args.input)
        with patch("huggingface_hub.hf_hub_download",
                   side_effect=cached_or_missing) as get:
            stt.fetch_model(args.fetch_model, Reporter(True, stream))
        online = [call for call in get.call_args_list
                  if not call.kwargs.get("local_files_only")]
        self.assertEqual([call.kwargs["filename"] for call in online],
                         ["vad.safetensors"])
        self.assertTrue(all(call.kwargs["repo_id"] == gigaam.MODEL_ID
                            for call in get.call_args_list))
        self.assertTrue(all(call.kwargs["revision"] == gigaam.MODEL_REVISION
                            for call in get.call_args_list))
        self.assertIn("model_downloading", stream.getvalue())

    def test_unknown_model_name_is_an_error(self):
        with self.assertRaises(AppError) as raised:
            stt.fetch_model("missing", Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, "model_unavailable")
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            stt.build_parser().parse_args(["--fetch-model", "missing"])

    def test_main_fetches_assets_instead_of_transcribing(self):
        args = types.SimpleNamespace(input=None, group_sec=120, events=True,
                                     model="gigaam", fetch_model="gigaam")
        with patch("stt.argparse.ArgumentParser.parse_args", return_value=args), \
                patch("stt.fetch_model") as fetch, patch("stt.run") as run:
            stt.main()
        fetch.assert_called_once()
        run.assert_not_called()


class ListModelsTests(unittest.TestCase):
    def test_list_models_event_lists_usable_models_with_languages(self):
        stream = io.StringIO()
        args = stt.build_parser().parse_args(["--list-models", "--events"])
        self.assertIsNone(args.input)
        with patch("stt.available_models", return_value=(gigaam, whisper)):
            stt.list_models(Reporter(True, stream))
        event = json.loads(stream.getvalue().splitlines()[-1])
        self.assertEqual(event["event"], "models")
        self.assertEqual([entry["name"] for entry in event["models"]],
                         ["gigaam", "whisper"])
        gigaam_entry = event["models"][0]
        self.assertEqual(gigaam_entry["languages"][:1], [["ru", "Русский"]])
        whisper_entry = event["models"][1]
        self.assertIn(["ja", "Японский"], whisper_entry["languages"])

    def test_main_lists_models_instead_of_transcribing(self):
        args = types.SimpleNamespace(input=None, group_sec=120, events=True,
                                     model="gigaam", fetch_model=None,
                                     list_models=True)
        with patch("stt.argparse.ArgumentParser.parse_args", return_value=args), \
                patch("stt.list_models") as listing, patch("stt.run") as run:
            stt.main()
        listing.assert_called_once()
        run.assert_not_called()


class BackendDispatchTests(unittest.TestCase):
    def test_gigaam_peak_memory_estimate_matches_the_documented_profile(self):
        # ~1.5 GB of weights plus the decoded waveform (64 KB/s of audio):
        # 2.6 GiB at five hours.
        five_hours = gigaam.required_memory_bytes(18000)
        self.assertAlmostEqual(five_hours / 1024 ** 3, 2.6, delta=0.1)

    def test_whisper_spec_yields_segments_without_raw_text(self):
        produced = [types.SimpleNamespace(start=0.0, end=2.0,
                                          text="Привет мир.", words=[])]
        stream = io.StringIO()
        model = Mock()
        pipeline = Mock()
        pipeline.transcribe.return_value = (iter(produced),
                                            types.SimpleNamespace())
        with patch("huggingface_hub.hf_hub_download",
                   return_value="/cache/snapshots/rev/model.bin"), \
                patch("faster_whisper.WhisperModel", return_value=model), \
                patch("faster_whisper.transcribe.BatchedInferencePipeline",
                      return_value=pipeline), \
                patch("faster_whisper.audio.decode_audio",
                      return_value=[0.0] * 64000), \
                patch("faster_whisper.vad.get_speech_timestamps",
                      return_value=[{"start": 0, "end": 32000}]):
            e2e, raw, device = transcribe(
                Path("lecture.wav"), "ru", "cpu", True, False, 5.0,
                Reporter(True, stream), spec=whisper)

        self.assertEqual([segment.text for segment in e2e], ["Привет мир."])
        self.assertEqual(raw, [])
        self.assertEqual(device, "cpu")
        dumped = segments_to_dicts(e2e, raw, include_words=False,
                                   include_raw=True)
        self.assertEqual(dumped[0]["text"], "Привет мир.")
        self.assertNotIn("raw_text", dumped[0])
        self.assertTrue(pipeline.transcribe.call_args.kwargs["vad_filter"])
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertIn("model_loading",
                      [event["stage"] for event in events
                       if event["event"] == "stage"])


class SanitizeNameTests(unittest.TestCase):
    def test_long_names_are_stable_and_short_enough(self):
        name = "é" * 180 + ".wav"
        first = sanitize_name(name)
        self.assertEqual(first, sanitize_name(name))
        self.assertLessEqual(len(first.encode("utf-8")), 180)

    def test_windows_reserved_names_get_a_prefix(self):
        self.assertEqual(sanitize_name("CON.txt"), "_CON.txt")
        self.assertEqual(sanitize_name("nul"), "_nul")
