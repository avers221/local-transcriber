import os
import unittest
import json
import math
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QSignalSpy
from PyQt6.QtCore import QProcess
from gui import MainWindow
from stt_app.reporting import InferenceEta
from stt_app.transcription_runner import TranscriptionRunner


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

    def test_long_recording_eta_uses_observed_batch_speed(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "source", "duration_sec": 18504})
        window._on_event({"v": 1, "event": "device", "device": "cuda", "message": "cuda"})
        window._on_event({"v": 1, "event": "stage", "stage": "recognizing",
                          "message": "Распознавание"})
        window._on_event({"v": 1, "event": "inference_total", "total_segments": 100,
                          "total_audio_sec": 10000, "message": "VAD done"})
        for i in range(1, 3):
            window._on_event({"v": 1, "event": "inference_progress",
                              "processed_segments": i * 10,
                              "total_segments": 100,
                              "processed_audio_sec": i * 1000,
                              "total_audio_sec": 10000,
                              "batches": i, "message": "batch"})
            window.inference_eta.last_update -= 10
        window._on_event({"v": 1, "event": "inference_progress",
                          "processed_segments": 30, "total_segments": 100,
                          "processed_audio_sec": 5000, "total_audio_sec": 10000,
                          "batches": 3, "message": "batch"})
        self.assertEqual(window.progress.maximum(), 100)
        self.assertEqual(window.progress.value(), 50)
        self.assertIn("Осталось примерно 25 с", window.status.text())
        self.assertNotIn("фрагмент", window.status.text().lower())
        self.assertNotIn("фрагмент", window.log.toPlainText().lower())
        self.assertNotIn("Ориентировочное время", window.log.toPlainText())
        window.close()

    def test_inference_eta_starts_from_observed_batch_and_rejects_duplicates(self):
        eta = InferenceEta(warmup_intervals=1)
        def event(processed):
            return {"total_segments": 100, "processed_segments": processed,
                    "total_audio_sec": 1000, "processed_audio_sec": processed * 10,
                    "inference_elapsed_sec": processed / 10}
        self.assertTrue(eta.update(event(10), 0)["ready"])
        self.assertIsNone(eta.update(event(10), 1))
        self.assertTrue(eta.update(event(20), 10)["ready"])
        state = eta.update(event(30), 20)
        self.assertTrue(state["ready"])
        self.assertEqual(state["eta_sec"], 70)
        done = eta.update(event(100), 30)
        self.assertEqual(done["eta_sec"], 0)

    def test_eta_smooths_one_slow_batch_outlier(self):
        eta = InferenceEta(warmup_intervals=2, window=5)
        events = [(10, 1), (20, 2), (30, 20), (40, 21), (50, 22), (60, 23)]
        state = None
        for processed, now in events:
            state = eta.update({"total_segments": 100,
                                "processed_segments": processed,
                                "total_audio_sec": 100,
                                "processed_audio_sec": processed,
                                "inference_elapsed_sec": now}, now)
        self.assertTrue(state["ready"])
        self.assertLess(state["eta_sec"], 200)
        self.assertTrue(math.isfinite(state["eta_sec"]))

    def test_first_batch_provides_a_coarse_eta_from_real_elapsed_time(self):
        eta = InferenceEta()
        state = eta.update({"total_segments": 100, "processed_segments": 10,
                            "total_audio_sec": 10000, "processed_audio_sec": 1000,
                            "inference_elapsed_sec": 20}, 20)
        self.assertTrue(state["ready"])
        self.assertEqual(state["eta_sec"], 180)

    def test_eta_scales_by_audio_seconds_not_number_of_segments(self):
        eta = InferenceEta(warmup_intervals=1)
        updates = [
            {"total_segments": 100, "processed_segments": 10,
             "total_audio_sec": 10000, "processed_audio_sec": 1000},
            {"total_segments": 100, "processed_segments": 20,
             "total_audio_sec": 10000, "processed_audio_sec": 2000},
            {"total_segments": 100, "processed_segments": 30,
             "total_audio_sec": 10000, "processed_audio_sec": 5000},
        ]
        eta.update({**updates[0], "inference_elapsed_sec": 10}, 10)
        eta.update({**updates[1], "inference_elapsed_sec": 10}, 10)
        state = eta.update({**updates[2], "inference_elapsed_sec": 20}, 20)
        self.assertAlmostEqual(state["eta_sec"], 50 / 3)

    def test_fragmented_events_and_stderr(self):
        window = MainWindow()
        events = [
            {"v": 1, "event": "device", "device": "cuda", "message": "Устройство: cuda"},
            {"v": 1, "event": "completed", "message": "Готово",
             "json_path": "/tmp/имя и файл.json", "md_path": "/tmp/имя и файл.md",
             "elapsed_sec": 1.0},
        ]
        data = "\n".join(json.dumps(e, ensure_ascii=False) for e in events).encode()
        for byte in data:
            window.runner.consume_stdout(bytes([byte]))
        window.runner.consume_stdout(b"", final=True)
        window.runner.consume_stderr("Ошибка модели".encode(), final=True)
        self.assertEqual(window.device, "cuda")
        self.assertTrue(window.completed)
        self.assertEqual(window.json_path.name, "имя и файл.json")
        self.assertIn("Ошибка модели", window.output_lines)
        window.close()

    def test_invalid_known_events_do_not_reach_gui_handler(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"completed","message":"done"}\n'
            b'{"v":1,"event":"stage","message":"stage"}\n'
            b'{"v":1,"event":"download_progress","file":4,\n}'
        )
        self.assertEqual(received, [])
        self.assertEqual(len(invalid), 3)

    def test_unknown_v1_event_is_ignored_for_forward_compatibility(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(b'{"v":1,"event":"future_event"}\n')
        self.assertEqual(received, [])
        self.assertEqual(invalid, [])

    def test_wrong_event_field_types_are_rejected(self):
        runner = TranscriptionRunner()
        invalid = []
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"inference_progress","message":"x",'
            b'"processed_segments":"2","total_segments":3,\n'
        )
        self.assertEqual(len(invalid), 1)

    def test_warning_explanation_is_not_repeated(self):
        window = MainWindow()
        line = b"cache-system uses symlinks by default\n"
        window.runner.consume_stderr(line + line)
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
                  "json_path": "result.json", "md_path": "result.md",
                  "elapsed_sec": 0.5}), flush=True)
''')
            output = QSignalSpy(window.runner.process.readyReadStandardOutput)
            finished = QSignalSpy(window.runner.process.finished)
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
            started = QSignalSpy(window.runner.process.started)
            finished = QSignalSpy(window.runner.process.finished)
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
            finished = QSignalSpy(window.runner.process.finished)
            self.assertTrue(finished.wait(5000))
            self.assertIn("model failed", critical.call_args.args[2])
            self.assertEqual(window.progress.value(), 0)

    def test_runner_reports_runtime_process_errors_and_stops_child(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            runner = TranscriptionRunner()
            runner.start(worker, Path(directory) / "input.wav", "ru")
            started = QSignalSpy(runner.process.started)
            errors = QSignalSpy(runner.process_error)
            finished = QSignalSpy(runner.finished)
            self.assertTrue(started.wait(5000))

            runner._on_error(QProcess.ProcessError.ReadError)

            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0][0], "ReadError")
            self.assertTrue(finished.wait(5000))
            self.assertFalse(finished[0][1])
            self.assertIsNone(runner.process)

    def test_runner_stop_terminates_child(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            runner = TranscriptionRunner()
            runner.start(worker, Path(directory) / "input.wav", "ru")
            started = QSignalSpy(runner.process.started)
            finished = QSignalSpy(runner.finished)
            self.assertTrue(started.wait(5000))

            runner.stop()

            if not len(finished):
                self.assertTrue(finished.wait(1000))
            self.assertTrue(finished[0][1])
            self.assertIsNone(runner.process)

    def test_closing_window_stops_transcription_process(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            source = Path(directory) / "input.wav"
            source.touch()
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            window = MainWindow()
            window.file_edit.setText(str(source))
            with patch("gui.STT_SCRIPT", worker):
                window.start()
            process = window.runner.process
            started = QSignalSpy(process.started)
            finished = QSignalSpy(window.runner.finished)
            self.assertTrue(started.wait(5000))

            window.close()

            if not len(finished):
                self.assertTrue(finished.wait(1000))
            self.assertTrue(finished[0][1])
            self.assertIsNone(window.runner.process)


if __name__ == "__main__":
    unittest.main()
