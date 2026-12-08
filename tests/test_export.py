import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stt import run
from core.errors import AppError
from core.export import (build_json, build_markdown, output_paths_for,
                         save_outputs, segments_to_dicts)
from core.reporting import Reporter
from models import whisper
from models.model_download import MODEL_REVISION


class ExportTests(unittest.TestCase):
    def test_segment_conversion_preserves_optional_words_and_raw_text(self):
        word = SimpleNamespace(start=0.1, end=0.3, text="Hello")
        segment = SimpleNamespace(start=0, end=1.2, text="Hello.", words=[word])
        raw = [SimpleNamespace(text="hello")]

        result = segments_to_dicts([segment], raw, include_words=True,
                                   include_raw=True)

        self.assertEqual(result, [{
            "start": 0.0, "end": 1.2, "text": "Hello.",
            "words": [{"start": 0.1, "end": 0.3, "text": "Hello"}],
            "raw_text": "hello",
        }])

    def test_empty_raw_and_words_are_omitted(self):
        segment = SimpleNamespace(start=0, end=1, text="Hello.", words=[])
        self.assertEqual(segments_to_dicts([segment], [], True, True), [
            {"start": 0.0, "end": 1.0, "text": "Hello."},
        ])

    def test_text_fields_are_stripped_of_the_padding_models_add(self):
        # faster-whisper pads every segment with a leading space; the JSON is
        # read by a later stage, so the fields must arrive trimmed.
        segment = SimpleNamespace(start=0, end=1.2, text="  Hello. ")
        raw = [SimpleNamespace(text=" hello  ")]

        result = segments_to_dicts([segment], raw, include_words=False,
                                   include_raw=True)

        self.assertEqual(result, [
            {"start": 0.0, "end": 1.2, "text": "Hello.", "raw_text": "hello"},
        ])

    def test_whisper_words_expose_the_word_attribute(self):
        # faster-whisper's Word carries the token in ``word``, not ``text``.
        word = SimpleNamespace(start=0.1, end=0.3, word="Hello")
        segment = SimpleNamespace(start=0, end=1.2, text="Hello.", words=[word])

        result = segments_to_dicts([segment], [], include_words=True,
                                   include_raw=False)

        self.assertEqual(result[0]["words"],
                         [{"start": 0.1, "end": 0.3, "text": "Hello"}])

    def test_json_and_markdown_exports_keep_existing_schema_and_grouping(self):
        source = Path("lecture.wav")
        segments = [
            {"start": 0, "end": 70, "text": "First paragraph."},
            {"start": 70, "end": 140, "text": "Second paragraph."},
        ]
        data = build_json(source, 140, "model", "ru", "cpu", segments)
        markdown = build_markdown(source, 140, "model", segments, 120)

        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["processing"]["model_revision"], MODEL_REVISION)
        self.assertEqual(data["segments"], segments)
        self.assertIn("**[00:00:00]** First paragraph. Second paragraph.", markdown)

    def test_output_paths_preserve_source_extension(self):
        json_path, md_path = output_paths_for(Path("lecture.mp4"))
        self.assertEqual(json_path, Path("lecture.mp4.stt/lecture.mp4.json"))
        self.assertEqual(md_path, Path("lecture.mp4.stt/lecture.mp4.md"))

    def test_markdown_rejects_non_positive_group_duration(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            build_markdown(Path("lecture.wav"), 1, "model", [], 0)

    def test_safe_save_replaces_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "result.json"
            md_path = Path(directory) / "result.md"
            json_path.write_text("old json", encoding="utf-8")
            md_path.write_text("old markdown", encoding="utf-8")

            save_outputs(json_path, md_path, '{"new": true}', "# New")

            self.assertEqual(json_path.read_text(encoding="utf-8"), '{"new": true}')
            self.assertEqual(md_path.read_text(encoding="utf-8"), "# New")
            self.assertEqual({p.name for p in Path(directory).iterdir()},
                             {"result.json", "result.md"})

    def test_staging_failure_preserves_existing_outputs_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "result.json"
            md_path = Path(directory) / "result.md"
            json_path.write_text("old json", encoding="utf-8")
            md_path.write_text("old markdown", encoding="utf-8")

            from core import export
            original = export._write_temp_file
            calls = 0

            def fail_second(destination, content):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("disk full")
                return original(destination, content)

            with patch.object(export, "_write_temp_file", side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_outputs(json_path, md_path, '{"new": true}', "# New")

            self.assertEqual(json_path.read_text(encoding="utf-8"), "old json")
            self.assertEqual(md_path.read_text(encoding="utf-8"), "old markdown")
            self.assertEqual({p.name for p in Path(directory).iterdir()},
                             {"result.json", "result.md"})

    def test_replacement_failure_preserves_unreplaced_markdown_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "result.json"
            md_path = Path(directory) / "result.md"
            json_path.write_text("old json", encoding="utf-8")
            md_path.write_text("old markdown", encoding="utf-8")

            with patch("core.export.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    save_outputs(json_path, md_path, '{"new": true}', "# New")

            self.assertEqual(json_path.read_text(encoding="utf-8"), "old json")
            self.assertEqual(md_path.read_text(encoding="utf-8"), "old markdown")
            self.assertEqual({p.name for p in Path(directory).iterdir()},
                             {"result.json", "result.md"})

    def test_run_writes_outputs_and_emits_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lecture.wav"
            source.touch()
            segment = SimpleNamespace(start=0, end=5, text="A lecture.", words=[])
            raw = SimpleNamespace(text="a lecture")
            events = io.StringIO()
            args = argparse.Namespace(input=source, group_sec=120, words=False,
                                      no_raw=False, language="ru", device="cpu")

            with patch("stt.probe_duration", return_value=5), \
                    patch("stt.transcribe", return_value=([segment], [raw], "cpu")):
                run(args, Reporter(True, events))

            json_path, md_path = output_paths_for(source)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["segments"][0]["text"], "A lecture.")
            self.assertEqual(payload["segments"][0]["raw_text"], "a lecture")
            self.assertIn("A lecture.", md_path.read_text(encoding="utf-8"))
            emitted = [json.loads(line) for line in events.getvalue().splitlines()]
            self.assertEqual(emitted[-1]["event"], "completed")
            self.assertEqual(emitted[-1]["json_path"], str(json_path))

    def test_run_preserves_options_words_raw_and_timestamp_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lecture.wav"
            source.touch()
            word = SimpleNamespace(start=0.1, end=0.5, text="A")
            segments = [SimpleNamespace(start=0, end=2, text="A.", words=[word]),
                        SimpleNamespace(start=2, end=4, text="B.", words=[])]
            raw = [SimpleNamespace(text="a"), SimpleNamespace(text="b")]
            events = io.StringIO()
            args = argparse.Namespace(input=source, group_sec=2, words=True,
                                      no_raw=False, language="ru", device="cpu")
            with patch("stt.probe_duration", return_value=4), \
                    patch("stt.transcribe", return_value=(segments, raw, "cpu")):
                run(args, Reporter(True, events))
            json_path, md_path = output_paths_for(source)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["segments"][0]["words"], [
                {"start": 0.1, "end": 0.5, "text": "A"}])
            self.assertEqual([part["raw_text"] for part in payload["segments"]],
                             ["a", "b"])
            markdown = md_path.read_text(encoding="utf-8")
            self.assertIn("**[00:00:00]** A.", markdown)
            self.assertIn("**[00:00:02]** B.", markdown)

    def test_run_supports_empty_segments_and_no_raw(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "silent.wav"
            source.touch()
            events = io.StringIO()
            args = argparse.Namespace(input=source, group_sec=120, words=False,
                                      no_raw=True, language="ru", device="cpu")
            with patch("stt.probe_duration", return_value=3), \
                    patch("stt.transcribe", return_value=([], [], "cpu")):
                run(args, Reporter(True, events))
            json_path, md_path = output_paths_for(source)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["segments"], [])
            self.assertIn("Длительность: 00:00:03", md_path.read_text(encoding="utf-8"))
            emitted = [json.loads(line) for line in events.getvalue().splitlines()]
            self.assertIn("warning", [event["event"] for event in emitted])
            self.assertEqual(emitted[-1]["event"], "completed")

    def test_run_writes_the_selected_model_spec_into_the_json(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lecture.wav"
            source.touch()
            segment = SimpleNamespace(start=0, end=5, text="A lecture.", words=[])
            events = io.StringIO()
            args = argparse.Namespace(input=source, group_sec=120, words=False,
                                      no_raw=False, language="ru", device="cpu",
                                      model="whisper")

            with patch("stt.probe_duration", return_value=5), \
                    patch("stt.transcribe", return_value=([segment], [], "cpu")):
                run(args, Reporter(True, events))

            json_path, md_path = output_paths_for(source)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["processing"]["model"], whisper.MODEL_ID)
            self.assertEqual(payload["processing"]["model_revision"],
                             whisper.MODEL_REVISION)
            self.assertEqual(payload["processing"]["segmentation"],
                             whisper.SEGMENTATION)
            self.assertIn(whisper.MODEL_ID, md_path.read_text(encoding="utf-8"))

    def test_json_segmentation_defaults_to_the_pinned_gigaam_value(self):
        data = build_json(Path("lecture.wav"), 140, "model", "ru", "cpu", [])
        self.assertEqual(data["processing"]["segmentation"],
                         "vad (built into the model's transcribe_longform)")

    def test_run_rejects_an_unknown_model_name(self):
        args = argparse.Namespace(input=Path("lecture.wav"), group_sec=120,
                                  words=False, no_raw=False, language="ru",
                                  device="cpu", model="missing")
        with self.assertRaises(AppError) as raised:
            run(args, Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, "model_unavailable")

    def test_run_does_not_emit_completed_when_output_save_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lecture.wav"
            source.touch()
            segment = SimpleNamespace(start=0, end=5, text="A lecture.", words=[])
            events = io.StringIO()
            args = argparse.Namespace(input=source, group_sec=120, words=False,
                                      no_raw=False, language="ru", device="cpu")

            with patch("stt.probe_duration", return_value=5), \
                    patch("stt.transcribe", return_value=([segment], [], "cpu")), \
                    patch("stt.save_outputs", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    run(args, Reporter(True, events))

            emitted = [json.loads(line) for line in events.getvalue().splitlines()]
            self.assertNotIn("completed", [event["event"] for event in emitted])


if __name__ == "__main__":
    unittest.main()
