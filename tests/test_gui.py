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

    def test_long_recording_does_not_get_a_fake_estimate(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "source", "duration_sec": 18504})
        window._on_event({"v": 1, "event": "device", "device": "cuda", "message": "cuda"})
        window._on_event({"v": 1, "event": "stage", "stage": "recognizing",
                          "message": "Распознавание"})
        for elapsed in (1, 236, 1944, 20000):
            with self.subTest(elapsed=elapsed):
                window.started_at = time.monotonic() - elapsed
                window._tick()
                self.assertEqual(window.progress.maximum(), 0)
                self.assertNotIn("%", window.status.text())
                self.assertNotIn("Осталось", window.status.text())
                self.assertIn("недоступны", window.status.text())
        self.assertNotIn("Ориентировочное время", window.log.toPlainText())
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
        self.assertNotIn("cache-system", window.log.toPlainText())
        self.assertEqual(window.technical_log.toPlainText().count("cache-system"), 2)
        window.close()

    def test_download_uses_real_bytes_and_does_not_tick_forward(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "download_progress", "file": "weights",
                          "downloaded_bytes": 25_000_000, "total_bytes": 100_000_000,
                          "bytes_per_sec": 1_000_000})
        window._tick()
        self.assertEqual(window.progress.value(), 25)
        self.assertIn("25.0 МБ из 100.0 МБ", window.status.text())
        window._on_event({"v": 1, "event": "stage", "stage": "model_loading",
                          "message": "Загрузка модели в память"})
        window._tick()
        self.assertIsNone(window.download_event)
        self.assertEqual(window.progress.maximum(), 0)
        window.close()

    def test_download_unknown_size_has_no_percentage(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "download_progress", "file": "weights",
                          "downloaded_bytes": 100, "total_bytes": None,
                          "bytes_per_sec": 0})
        self.assertEqual(window.progress.maximum(), 0)
        self.assertNotIn("Осталось", window.status.text())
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
