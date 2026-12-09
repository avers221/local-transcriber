"""Whisper spec: pinned repository data, probe, offline loading and progress."""

import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError

from core.errors import AppError, GPU_OUT_OF_MEMORY
from core.export import segments_to_dicts
from core.reporting import Reporter
from models import registry, whisper

# The full Whisper language set, in faster-whisper's own order, plus "auto".
WHISPER_LANGUAGE_CODES = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs",
    "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi",
    "fo", "fr", "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy",
    "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
    "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru",
    "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
    "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
    "yi", "yo", "zh", "yue",
]


class WhisperSpecTests(unittest.TestCase):
    def test_repo_revision_and_files_are_pinned(self):
        self.assertEqual(whisper.MODEL_ID,
                         "dropbox-dash/faster-whisper-large-v3-turbo")
        self.assertEqual(whisper.MODEL_REVISION,
                         "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf")
        self.assertEqual(whisper.MODEL_FILES, (
            "config.json", "model.bin", "preprocessor_config.json",
            "tokenizer.json", "vocabulary.json"))

    def test_language_table_is_whisper_full_set_plus_auto(self):
        codes = [code for code, _label in whisper.LANGUAGES]
        self.assertEqual(codes[0], "auto")
        self.assertEqual(codes[1:], WHISPER_LANGUAGE_CODES)
        self.assertTrue(all(label for _code, label in whisper.LANGUAGES))

    def test_probe_checks_every_pinned_file_in_the_local_cache_only(self):
        def cached_or_missing(**kwargs):
            if kwargs["filename"] == "model.bin":
                raise LocalEntryNotFoundError("Missing")
            return "cached"

        with patch("huggingface_hub.hf_hub_download",
                   side_effect=cached_or_missing) as get:
            self.assertFalse(whisper.is_available())
        self.assertTrue(all(call.kwargs["local_files_only"]
                            for call in get.call_args_list))
        with patch("huggingface_hub.hf_hub_download", return_value="cached"):
            self.assertTrue(whisper.is_available())

    def test_registry_knows_the_whisper_backend(self):
        self.assertIs(registry.get_model("whisper"), whisper)

    def test_peak_memory_estimate_matches_the_measured_profile(self):
        # Measured on the batched pipeline: ~1.8 GB after the model loads
        # plus ~0.22 MB per second of audio — 5.7 GiB at five hours.
        five_hours = whisper.required_memory_bytes(18000)
        self.assertAlmostEqual(five_hours / 1024 ** 3, 5.7, delta=0.1)
        self.assertGreater(whisper.required_memory_bytes(60),
                           whisper.required_memory_bytes(0))


class WhisperLoadTests(unittest.TestCase):
    def _snapshot(self, directory):
        """A local snapshot the way ``prepare_model`` leaves it behind."""
        snapshot = Path(directory) / "snapshots" / whisper.MODEL_REVISION
        snapshot.mkdir(parents=True)
        for name in whisper.MODEL_FILES:
            (snapshot / name).touch()
        return snapshot

    @contextmanager
    def _fake_model(self, directory, **factory_options):
        """The populated snapshot plus the two collaborators ``load`` uses."""
        snapshot = self._snapshot(directory)
        with patch("huggingface_hub.hf_hub_download",
                   return_value=str(snapshot / "model.bin")) as hub, \
                patch("faster_whisper.WhisperModel",
                      **factory_options) as factory:
            yield snapshot, factory, hub

    def test_model_is_built_from_the_local_snapshot_with_no_network_attempt(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory) as (snapshot, factory, hub):
            whisper.load(Reporter(False, io.StringIO()), device="cpu", fp16=False)

        factory.assert_called_once()
        self.assertEqual(Path(factory.call_args.args[0]), snapshot)
        self.assertTrue(all(call.kwargs["local_files_only"]
                            for call in hub.call_args_list))

    def test_compute_type_is_int8_on_cpu_and_float16_on_cuda(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory) as (_snapshot, factory, _hub):
            whisper.load(Reporter(False, io.StringIO()), device="cpu", fp16=False)
            cpu_type = factory.call_args.kwargs["compute_type"]
            whisper.load(Reporter(False, io.StringIO()), device="cuda", fp16=False)
            cuda_type = factory.call_args.kwargs["compute_type"]
        self.assertEqual(cpu_type, "int8")
        self.assertEqual(cuda_type, "float16")

    def test_auto_device_is_resolved_to_concrete_hardware(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory) as (_snapshot, factory, _hub):
            with patch("ctranslate2.get_cuda_device_count", return_value=0):
                whisper.load(Reporter(False, io.StringIO()), device="auto", fp16=False)
                without_gpu = (factory.call_args.kwargs["device"],
                               factory.call_args.kwargs["compute_type"])
            with patch("ctranslate2.get_cuda_device_count", return_value=1):
                whisper.load(Reporter(False, io.StringIO()), device="auto", fp16=False)
                with_gpu = (factory.call_args.kwargs["device"],
                            factory.call_args.kwargs["compute_type"])
        self.assertEqual(without_gpu, ("cpu", "int8"))
        self.assertEqual(with_gpu, ("cuda", "float16"))

    def test_cuda_out_of_memory_at_load_keeps_the_gpu_code(self):
        failure = RuntimeError("CUDA out of memory")
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory, side_effect=failure):
            with self.assertRaises(AppError) as raised:
                whisper.load(Reporter(False, io.StringIO()), device="cuda", fp16=False)
        self.assertEqual(raised.exception.code, GPU_OUT_OF_MEMORY)
        self.assertIs(raised.exception.__cause__, failure)

    def test_a_non_memory_load_failure_is_not_mislabeled_as_gpu_memory(self):
        failure = RuntimeError("Unable to open file 'model.bin'")
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory, side_effect=failure):
            with self.assertRaises(RuntimeError) as raised:
                whisper.load(Reporter(False, io.StringIO()), device="cuda", fp16=False)
        self.assertIs(raised.exception, failure)

    def test_out_of_memory_on_cpu_is_not_reported_as_a_gpu_failure(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory,
                                 side_effect=MemoryError("no RAM left")):
            with self.assertRaises(MemoryError):
                whisper.load(Reporter(False, io.StringIO()), device="cpu", fp16=False)


class FakeBatchedPipeline:
    """Stands in for ``BatchedInferencePipeline``: records the call, hands
    back a lazy segment generator the way the real pipeline does."""

    def __init__(self, segments=(), info=None):
        self.segments = segments
        self.info = info if info is not None else SimpleNamespace()
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter(self.segments), self.info


class WhisperProgressTests(unittest.TestCase):
    @contextmanager
    def _audio_layer(self, chunks):
        """The two collaborators the adapter reaches for before inference."""
        with patch("faster_whisper.audio.decode_audio",
                   return_value=[0.0] * 64000) as decode, \
                patch("faster_whisper.vad.get_speech_timestamps",
                      return_value=chunks):
            yield decode

    @staticmethod
    def _events(stream):
        return [json.loads(line) for line in stream.getvalue().splitlines()]

    @contextmanager
    def _pipeline(self, segments=(), info=None):
        """The batched pipeline collaborator: records kwargs, yields segments."""
        pipeline = FakeBatchedPipeline(segments, info)
        with patch("faster_whisper.transcribe.BatchedInferencePipeline",
                   return_value=pipeline):
            yield pipeline

    def test_auto_language_reaches_the_pipeline_as_none(self):
        # "auto" is a label for humans, not a language code: faster-whisper's
        # tokenizer rejects it with ValueError. None means "detect the
        # language", which is what the batched pipeline already does.
        chunks = [{"start": 0, "end": 32000}]
        produced = [SimpleNamespace(start=0.0, end=2.0)]
        stream = io.StringIO()

        with self._audio_layer(chunks), self._pipeline(produced) as pipeline:
            whisper.transcribe_with_progress(
                object(), Path("lecture.wav"), "auto", False,
                Reporter(True, stream))

        self.assertEqual(len(pipeline.calls), 1)
        self.assertIsNone(pipeline.calls[0]["language"])

    def test_totals_come_from_vad_and_every_segment_reports_progress(self):
        # Two speech chunks, 0.0–2.0 s and 3.0–4.0 s: 3.0 s of speech in
        # total, with a two-second pause between them.
        chunks = [{"start": 0, "end": 32000}, {"start": 48000, "end": 64000}]
        produced = [SimpleNamespace(start=0.0, end=2.0),
                    SimpleNamespace(start=3.0, end=4.0)]
        stream = io.StringIO()

        with self._audio_layer(chunks) as decode, self._pipeline(produced) \
                as pipeline:
            result = whisper.transcribe_with_progress(
                object(), Path("lecture.wav"), "ru", False, Reporter(True, stream))

        events = self._events(stream)
        self.assertEqual([event["event"] for event in events],
                         ["inference_total", "inference_progress",
                          "inference_progress"])
        self.assertEqual(events[0]["total_segments"], 2)
        self.assertEqual(events[0]["total_audio_sec"], 3.0)
        self.assertEqual([event["processed_segments"] for event in events[1:]],
                         [1, 2])
        self.assertEqual([event["processed_audio_sec"] for event in events[1:]],
                         [2.0, 3.0])
        self.assertTrue(all(event["total_segments"] == 2 for event in events[1:]))
        self.assertTrue(all(event["total_audio_sec"] == 3.0
                            for event in events[1:]))
        self.assertTrue(all("inference_elapsed_sec" in event
                            for event in events[1:]))
        decode.assert_called_once()
        self.assertEqual(pipeline.calls[0]["language"], "ru")
        self.assertTrue(pipeline.calls[0]["vad_filter"])
        self.assertFalse(pipeline.calls[0]["word_timestamps"])
        self.assertEqual(result.segments, produced)

    def test_word_timestamps_reach_the_model_and_the_json(self):
        words = [SimpleNamespace(start=0.0, end=0.4, text="Привет")]
        produced = [SimpleNamespace(start=0.0, end=2.0, text="Привет мир.",
                                    words=words)]
        stream = io.StringIO()

        with self._audio_layer([{"start": 0, "end": 32000}]), \
                self._pipeline(produced) as pipeline:
            result = whisper.transcribe_with_progress(
                object(), Path("lecture.wav"), "ru", True, Reporter(True, stream))

        self.assertTrue(pipeline.calls[0]["word_timestamps"])
        dumped = segments_to_dicts(result.segments, [], include_words=True,
                                   include_raw=False)
        self.assertEqual(dumped[0]["words"],
                         [{"start": 0.0, "end": 0.4, "text": "Привет"}])

    def test_no_speech_reports_zero_totals_and_emits_no_progress(self):
        stream = io.StringIO()

        with self._audio_layer([]), self._pipeline([]):
            result = whisper.transcribe_with_progress(
                object(), Path("lecture.wav"), "ru", False, Reporter(True, stream))

        events = self._events(stream)
        self.assertEqual([event["event"] for event in events],
                         ["inference_total"])
        self.assertEqual(events[0]["total_segments"], 0)
        self.assertEqual(events[0]["total_audio_sec"], 0.0)
        self.assertEqual(result.segments, [])

    def test_counters_reach_the_total_only_after_the_last_segment(self):
        # Five minute-long speech chunks, thirty ten-second segments: Whisper
        # yields more segments than VAD chunks, so counting segments would hit
        # the ceiling after the fifth one and freeze every later update.
        chunks = [{"start": index * 60 * 16000, "end": (index + 1) * 60 * 16000}
                  for index in range(5)]
        produced = [SimpleNamespace(start=float(index * 10),
                                    end=float(index * 10 + 10))
                    for index in range(30)]
        stream = io.StringIO()

        with self._audio_layer(chunks), self._pipeline(produced):
            whisper.transcribe_with_progress(
                object(), Path("lecture.wav"), "ru", False,
                Reporter(True, stream))

        progress = [event for event in self._events(stream)
                    if event["event"] == "inference_progress"]
        processed = [event["processed_segments"] for event in progress]
        self.assertEqual(processed, sorted(processed))
        self.assertEqual(processed[-1], 5)
        self.assertNotIn(5, processed[:-1])
        self.assertTrue(all(event["processed_audio_sec"] <= 300.0
                            for event in progress))


if __name__ == "__main__":
    unittest.main()
