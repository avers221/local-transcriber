"""Opt-in end-to-end transcription regression against the pinned model."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUN_REGRESSION = os.environ.get("STT_MODEL_REGRESSION") == "1"


@unittest.skipUnless(RUN_REGRESSION,
                     "set STT_MODEL_REGRESSION=1 to load the 1.6 GB model")
class ModelRegressionTests(unittest.TestCase):
    def test_reference_audio_transcript_matches_expected_text(self):
        expected_path = ROOT / "example/expected/lecture_example.wav.json"
        audio_path = ROOT / "example/lecture_example.wav"
        expected = json.loads(expected_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / audio_path.name
            shutil.copyfile(audio_path, source)
            subprocess.run([
                sys.executable, str(ROOT / "stt.py"), str(source),
                "--language", "ru", "--device", "auto",
            ], check=True, capture_output=True, text=True, timeout=900)
            output_json = source.with_name(f"{source.name}.stt") / f"{source.name}.json"
            actual = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual([item["text"] for item in actual["segments"]],
                         [item["text"] for item in expected["segments"]])
        self.assertEqual([item.get("raw_text") for item in actual["segments"]],
                         [item.get("raw_text") for item in expected["segments"]])


if __name__ == "__main__":
    unittest.main()
