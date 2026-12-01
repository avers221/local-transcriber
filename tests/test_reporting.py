import unittest

from reporting import LineBuffer


class ReportingTests(unittest.TestCase):
    def test_fragmented_utf8_and_lines(self):
        stream = LineBuffer()
        data = "Устройство: cpu\r\nКонец".encode()
        lines = []
        for byte in data:
            lines.extend(stream.feed(bytes([byte])))
        lines.extend(stream.feed(b"", final=True))
        self.assertEqual(lines, ["Устройство: cpu", "Конец"])
