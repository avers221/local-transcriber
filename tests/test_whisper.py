"""Whisper spec: pinned repository data and the local availability probe."""

import unittest
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError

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


if __name__ == "__main__":
    unittest.main()
