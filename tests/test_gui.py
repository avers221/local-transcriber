import os
import unittest
import json
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from gui import MainWindow


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_log_expands(self):
        window = MainWindow()
        window.show()
        self.app.processEvents()
        before = window.log.height()
        window.resize(window.width(), window.height() + 200)
        self.app.processEvents()
        self.assertGreater(window.log.height(), before + 150)
        window.close()

    def test_exceeded_estimate_is_not_zero_remaining(self):
        window = MainWindow()
        window.started_at = window.stage_started_at = time.monotonic() - 100
        window.last_message_at = time.monotonic()
        window.expected_sec = 1
        window.recognize_started = True
        window._tick()
        self.assertIn("Расчётное время превышено", window.status.text())
        self.assertEqual(window.progress.value(), 99)
        window.close()

    def test_fragmented_events_and_stderr(self):
        window = MainWindow()
        events = [
            {"v": 1, "event": "device", "device": "cuda", "message": "Устройство: cuda"},
            {"v": 1, "event": "completed", "message": "Готово",
             "json_path": "/tmp/имя и файл.json", "md_path": "/tmp/имя и файл.md"},
        ]
        data = "\n".join(json.dumps(e, ensure_ascii=False) for e in events).encode()
        for byte in data:
            window._consume_stdout(bytes([byte]))
        window._consume_stdout(b"", final=True)
        window._consume_stderr("Ошибка модели".encode(), final=True)
        self.assertEqual(window.device, "cuda")
        self.assertTrue(window.completed)
        self.assertEqual(window.json_path.name, "имя и файл.json")
        self.assertIn("Ошибка модели", window.output_lines)
        window.close()

    def test_warning_explanation_is_not_repeated(self):
        window = MainWindow()
        line = b"cache-system uses symlinks by default\n"
        window._consume_stderr(line + line)
        self.assertEqual(window.log.toPlainText().count("Предупреждение, не ошибка"), 1)
        self.assertEqual(window.log.toPlainText().count("cache-system"), 2)
        window.close()


if __name__ == "__main__":
    unittest.main()
