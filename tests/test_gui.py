import os
import unittest
import json
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QSignalSpy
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

    def _start_worker(self, directory, script):
        worker = Path(directory) / "worker.py"
        worker.write_text(script, encoding="utf-8")
        source = Path(directory) / "input.wav"
        source.touch()
        window = MainWindow()
        window.file_edit.setText(str(source))
        with patch("gui.STT_SCRIPT", worker):
            window.start()
        self.addCleanup(window.close)
        return window

    def test_output_arrives_before_process_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            window = self._start_worker(directory, '''
import json, time
print(json.dumps({"v": 1, "event": "log", "message": "streaming"}), flush=True)
time.sleep(0.5)
print(json.dumps({"v": 1, "event": "completed", "message": "done",
                  "json_path": "result.json", "md_path": "result.md"}), flush=True)
''')
            output = QSignalSpy(window.proc.readyReadStandardOutput)
            finished = QSignalSpy(window.proc.finished)
            self.assertTrue(output.wait(5000))
            self.assertIn("streaming", window.log.toPlainText())
            self.assertEqual(len(finished), 0)
            self.assertFalse(window.start_btn.isEnabled())
            self.assertTrue(finished.wait(5000))
            self.assertTrue(window.completed)
            self.assertTrue(window.start_btn.isEnabled())
            self.assertEqual(window.progress.value(), 100)

    def test_cancel_does_not_show_error_dialog(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("gui.QMessageBox.critical") as critical:
            window = self._start_worker(directory, "import time; time.sleep(30)")
            started = QSignalSpy(window.proc.started)
            finished = QSignalSpy(window.proc.finished)
            self.assertTrue(started.wait(5000))
            window.cancel()
            self.assertFalse(window.start_btn.isEnabled())
            self.assertTrue(finished.wait(5000))
            self.assertFalse(critical.called)
            self.assertIn("Отменено", window.status.text())
            self.assertTrue(window.start_btn.isEnabled())

    def test_stderr_is_in_error_dialog(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("gui.QMessageBox.critical") as critical:
            window = self._start_worker(directory,
                                        'import sys; print("model failed", file=sys.stderr); sys.exit(1)')
            finished = QSignalSpy(window.proc.finished)
            self.assertTrue(finished.wait(5000))
            self.assertIn("model failed", critical.call_args.args[2])
            self.assertEqual(window.progress.value(), 0)


if __name__ == "__main__":
    unittest.main()
