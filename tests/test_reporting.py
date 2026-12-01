import unittest
import io
import json

from reporting import LineBuffer, Reporter


class ReportingTests(unittest.TestCase):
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
