"""Whisper spec: pinned repository data, probe and offline loading."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError

from core.errors import AppError, GPU_OUT_OF_MEMORY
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
            whisper.load(device="cpu")

        factory.assert_called_once()
        self.assertEqual(Path(factory.call_args.args[0]), snapshot)
        self.assertTrue(all(call.kwargs["local_files_only"]
                            for call in hub.call_args_list))

    def test_compute_type_is_int8_on_cpu_and_float16_on_cuda(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory) as (_snapshot, factory, _hub):
            whisper.load(device="cpu")
            cpu_type = factory.call_args.kwargs["compute_type"]
            whisper.load(device="cuda")
            cuda_type = factory.call_args.kwargs["compute_type"]
        self.assertEqual(cpu_type, "int8")
        self.assertEqual(cuda_type, "float16")

    def test_auto_device_is_resolved_to_concrete_hardware(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory) as (_snapshot, factory, _hub):
            with patch("ctranslate2.get_cuda_device_count", return_value=0):
                whisper.load(device="auto")
                without_gpu = (factory.call_args.kwargs["device"],
                               factory.call_args.kwargs["compute_type"])
            with patch("ctranslate2.get_cuda_device_count", return_value=1):
                whisper.load(device="auto")
                with_gpu = (factory.call_args.kwargs["device"],
                            factory.call_args.kwargs["compute_type"])
        self.assertEqual(without_gpu, ("cpu", "int8"))
        self.assertEqual(with_gpu, ("cuda", "float16"))

    def test_cuda_out_of_memory_at_load_keeps_the_gpu_code(self):
        failure = RuntimeError("CUDA out of memory")
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory, side_effect=failure):
            with self.assertRaises(AppError) as raised:
                whisper.load(device="cuda")
        self.assertEqual(raised.exception.code, GPU_OUT_OF_MEMORY)
        self.assertIs(raised.exception.__cause__, failure)

    def test_a_non_memory_load_failure_is_not_mislabeled_as_gpu_memory(self):
        failure = RuntimeError("Unable to open file 'model.bin'")
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory, side_effect=failure):
            with self.assertRaises(RuntimeError) as raised:
                whisper.load(device="cuda")
        self.assertIs(raised.exception, failure)

    def test_out_of_memory_on_cpu_is_not_reported_as_a_gpu_failure(self):
        with tempfile.TemporaryDirectory() as directory, \
                self._fake_model(directory,
                                 side_effect=MemoryError("no RAM left")):
            with self.assertRaises(MemoryError):
                whisper.load(device="cpu")


if __name__ == "__main__":
    unittest.main()
