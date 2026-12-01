import unittest
import io
import json

from reporting import LineBuffer, Reporter, format_duration


class ReportingTests(unittest.TestCase):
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
