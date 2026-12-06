import unittest
import io
import json

from stt_app.reporting import (LineBuffer, Reporter, explain_download_warning,
                               InferenceEta, format_duration)


class ReportingTests(unittest.TestCase):
    def test_known_nonfatal_warnings(self):
        self.assertIn("не ошибка", explain_download_warning(
            "huggingface_hub cache-system uses symlinks by default"))
        self.assertIn("HTTP", explain_download_warning(
            "Xet Storage is enabled for this repo, but hf_xet is not installed"))
        self.assertIsNone(explain_download_warning("CUDA out of memory"))

    def test_durations(self):
        for seconds, expected in [(-1, "0 с"), (0, "0 с"), (59, "59 с"),
                                  (60, "1 мин 0 с"), (125, "2 мин 5 с"),
                                  (3661, "1 ч 1 мин 1 с")]:
            with self.subTest(seconds=seconds):
                self.assertEqual(format_duration(seconds), expected)

    def test_event_protocol(self):
        stream = io.StringIO()
        Reporter(True, stream).emit("completed", "Готово", json_path="имя и файл.json")
        event = json.loads(stream.getvalue())
        self.assertEqual(event["v"], 1)
        self.assertEqual(event["json_path"], "имя и файл.json")

    def test_fragmented_utf8_and_lines(self):
        stream = LineBuffer()
        data = "Устройство: cpu\r\nКонец".encode()
        lines = []
        for byte in data:
            lines.extend(stream.feed(bytes([byte])))
        lines.extend(stream.feed(b"", final=True))
        self.assertEqual(lines, ["Устройство: cpu", "Конец"])

    def test_eta_all_states_return_a_consistent_result_shape(self):
        expected = {"processed", "total", "processed_audio_sec",
                    "total_audio_sec", "remaining_audio_sec", "eta_sec",
                    "ready", "remaining"}
        cases = [
            (InferenceEta(), {"total_segments": 10, "processed_segments": 1,
                              "total_audio_sec": 100, "processed_audio_sec": 10}, 1),
            (InferenceEta(), {"total_segments": 10, "processed_segments": 10,
                              "total_audio_sec": 100, "processed_audio_sec": 100}, 3),
        ]
        for eta, event, now in cases:
            with self.subTest(processed=event["processed_segments"]):
                self.assertEqual(set(eta.update(event, now)), expected)

        warming = InferenceEta(warmup_intervals=2)
        warming.update({"total_segments": 10, "processed_segments": 1,
                        "total_audio_sec": 100, "processed_audio_sec": 10}, 1)
        state = warming.update({"total_segments": 10, "processed_segments": 2,
                                "total_audio_sec": 100, "processed_audio_sec": 20}, 2)
        self.assertEqual(set(state), expected)
