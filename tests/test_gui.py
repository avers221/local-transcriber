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
from PyQt6.QtCore import QProcess, Qt
from gui import MainWindow
from models import gigaam, whisper
from ui.transcription_runner import TranscriptionRunner
from core.errors import (
    ERROR_MESSAGES, GPU_OUT_OF_MEMORY, INPUT_NOT_FOUND, INVALID_INPUT_TYPE,
    MODEL_DOWNLOAD_FAILED, NO_SPEECH, PROCESS_START_FAILED,
)
from core.messages import (
    GUI_MESSAGES, PROCESSING_MESSAGES, REPORTING_MESSAGES, RESULT_MESSAGES,
    STAGE_MESSAGES,
)
from core.reporting import format_download, format_duration


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_details_log_expands_with_window(self):
        window = MainWindow()
        window.diagnostics.details_toggle.setChecked(True)
        window.show()
        self.app.processEvents()
        before = window.diagnostics.log.height()
        window.resize(window.width(), window.height() + 200)
        self.app.processEvents()
        self.assertGreater(window.diagnostics.log.height(), 0)
        self.assertGreater(window.diagnostics.log.height(), before - 10)
        window.close()

    def test_ready_view_uses_catalog_title_and_task_focused_widgets(self):
        window = MainWindow()
        self.assertEqual(window.pages.count(), 3)
        self.assertIs(window.pages.currentWidget(), window.ready_page)
        self.assertTrue(hasattr(window.ready_page, "selected_source"))
        self.assertTrue(window.ready_page.drop_target.acceptDrops())
        self.assertFalse(window.diagnostics.details_panel.isVisible())
        self.assertEqual(window.windowTitle(), GUI_MESSAGES["window_title"])
        window.close()

    def test_processing_page_exposes_stage_presentation(self):
        window = MainWindow()
        page = window.processing_page
        self.assertTrue(callable(getattr(page, "show_stage", None)))
        title, description = STAGE_MESSAGES["recognizing"]
        page.show_stage(title, description)
        self.assertEqual(page.stage_title.text(), title)
        self.assertEqual(page.stage_description.text(), description)
        window.close()

    def test_processing_page_renders_elapsed_waiting_and_cancel_action(self):
        window = MainWindow()
        page = window.processing_page
        cancelled = QSignalSpy(page.cancel_requested)
        page.set_elapsed(65)
        page.show_waiting_notice()
        self.assertEqual(page.elapsed_label.text(),
                         PROCESSING_MESSAGES["elapsed"].format(
                             duration=format_duration(65)))
        self.assertIn(PROCESSING_MESSAGES["waiting"], page.stage_description.text())
        page.cancel_btn.click()
        self.assertEqual(len(cancelled), 1)
        window.close()

    def test_result_page_exposes_success_presentation(self):
        window = MainWindow()
        page = window.result_page
        self.assertTrue(callable(getattr(page, "show_success", None)))
        page.show_success(duration_sec=49, elapsed_sec=12, no_speech=False)
        self.assertEqual(page.result_title.text(), RESULT_MESSAGES["success_title"])
        self.assertIn(format_duration(49), page.result_summary.text())
        window.close()

    def test_status_pages_show_stage_and_no_speech_outcome_without_dialogs(self):
        window = MainWindow()
        window.started_at = time.monotonic()
        window._handle_stage({"stage": "recognizing", "message": "VAD"})
        self.assertEqual(window.processing_page.stage_title.text(),
                         STAGE_MESSAGES["recognizing"][0])
        self.assertEqual(window.processing_page.stage_description.text(),
                         STAGE_MESSAGES["recognizing"][1])
        window.no_speech = True
        window.completed = True
        window._show_result()
        self.assertEqual(window.result_page.result_title.text(),
                         RESULT_MESSAGES["no_speech_title"])
        self.assertFalse(window.result_page.open_md_btn.isEnabled())
        window.close()

    def test_no_speech_outcome_uses_warning_code_and_survives_other_warnings(self):
        window = MainWindow()
        window.started_at = time.monotonic()
        window._on_event({"v": 1, "event": "warning", "code": NO_SPEECH,
                          "message": "First wording"})
        window._on_event({"v": 1, "event": "warning", "code": "other_warning",
                          "message": "Different wording"})
        window._show_result()
        self.assertEqual(window.result_page.result_title.text(),
                         RESULT_MESSAGES["no_speech_title"])
        self.assertFalse(window.result_page.open_md_btn.isEnabled())
        window.close()

    def test_error_page_expands_details_without_modal_dialog(self):
        window = MainWindow()
        message = "synthetic error detail"
        window._on_event({"v": 1, "event": "error", "code": GPU_OUT_OF_MEMORY,
                          "message": message})
        window._on_finished(1, False, False)
        self.assertIs(window.pages.currentWidget(), window.result_page)
        self.assertEqual(window.result_page.result_summary.text(), message)
        self.assertTrue(window.diagnostics.details_toggle.isChecked())
        window.close()

    def test_recovery_actions_follow_error_code_not_message(self):
        window = MainWindow()
        message = "synthetic wording may change"
        window._on_event({"v": 1, "event": "error", "code": GPU_OUT_OF_MEMORY,
                          "message": message})
        window._on_finished(1, False, False)
        self.assertFalse(window.result_page.retry_cpu_btn.isHidden())
        self.assertTrue(window.result_page.retry_download_btn.isHidden())
        self.assertEqual(window.result_page.result_summary.text(), message)
        window.close()

    def test_error_looking_stderr_does_not_enable_code_specific_recovery(self):
        window = MainWindow()
        window._on_stderr_line("CUDA out of memory")
        window._on_finished(1, False, False)
        self.assertTrue(window.result_page.retry_cpu_btn.isHidden())
        self.assertTrue(window.result_page.retry_download_btn.isHidden())
        self.assertEqual(window.result_page.result_summary.text(),
                         ERROR_MESSAGES["process_failed"])
        window.close()

    def test_killed_child_without_error_event_reports_ram_hint(self):
        # SIGKILL leaves no error event behind (unlike a Python exception,
        # which exits normally with code 1 after emitting one).
        window = MainWindow()
        window._on_finished(9, False, True)
        self.assertEqual(
            window.result_page.result_summary.text(),
            "Процесс был убит системой — вероятно, не хватило "
            "оперативной памяти. Подробности смотрите в журнале ядра: "
            "«journalctl -k».")
        self.assertTrue(window.result_page.retry_cpu_btn.isHidden())
        self.assertTrue(window.result_page.retry_download_btn.isHidden())
        window.close()

    def test_error_message_is_retained_after_diagnostic_log_limit(self):
        window = MainWindow()
        message = "synthetic future error detail"
        event = {"v": 1, "event": "error", "code": "future_error",
                 "message": message}
        window.runner.consume_stdout((json.dumps(event) + "\n").encode())
        for index in range(125):
            window.runner.consume_stdout(
                json.dumps({"v": 1, "event": "log", "message": f"later {index}"}).encode()
                + b"\n")
        window.runner.finished.emit(1, False, False)
        self.assertEqual(window.result_page.result_summary.text(), message)
        window.close()

    def test_failed_to_start_stops_timer_and_shows_catalog_message(self):
        window = MainWindow()
        window.timer.start()
        window._on_proc_error()
        self.assertFalse(window.timer.isActive())
        self.assertEqual(window.result_page.result_summary.text(),
                         ERROR_MESSAGES[PROCESS_START_FAILED])
        window.close()

    def test_only_codes_with_recovery_actions_offer_them(self):
        window = MainWindow()
        for code, cpu_retry, download_retry in (
            (GPU_OUT_OF_MEMORY, True, False),
            (MODEL_DOWNLOAD_FAILED, False, True),
            ("no_audio_stream", False, False),
            ("unknown_future_error", False, False),
        ):
            with self.subTest(code=code):
                window._reset_run_state()
                window._on_event({"v": 1, "event": "error", "code": code,
                                  "message": "Diagnostic message"})
                window._on_finished(1, False, False)
                self.assertEqual(not window.result_page.retry_cpu_btn.isHidden(), cpu_retry)
                self.assertEqual(not window.result_page.retry_download_btn.isHidden(), download_retry)
        window.close()

    def test_gpu_oom_exposes_explicit_cpu_retry_action(self):
        window = MainWindow()
        window._show_error("synthetic diagnostic", GPU_OUT_OF_MEMORY)
        self.assertFalse(window.result_page.retry_cpu_btn.isHidden())
        self.assertTrue(window.result_page.retry_download_btn.isHidden())
        window.close()

    def test_download_failure_exposes_explicit_retry_action(self):
        window = MainWindow()
        window._show_error("synthetic diagnostic", MODEL_DOWNLOAD_FAILED)
        self.assertFalse(window.result_page.retry_download_btn.isHidden())
        self.assertTrue(window.result_page.retry_cpu_btn.isHidden())
        window.close()

    def test_error_reset_hides_recovery_actions(self):
        window = MainWindow()
        window._show_error("synthetic diagnostic", GPU_OUT_OF_MEMORY)
        self.assertFalse(window.result_page.retry_cpu_btn.isHidden())
        window._prepare_another_run()
        self.assertTrue(window.result_page.retry_cpu_btn.isHidden())
        self.assertTrue(window.result_page.retry_download_btn.isHidden())
        window.close()

    def test_log_widgets_are_bounded_and_diagnostic_copy_is_available(self):
        window = MainWindow()
        self.assertGreater(window.diagnostics.log.document().maximumBlockCount(), 0)
        self.assertGreater(window.diagnostics.technical_log.document().maximumBlockCount(), 0)
        diagnostic = "synthetic diagnostic line"
        window._append_log(diagnostic)
        window.diagnostics.copy_diagnostics()
        self.assertIn(diagnostic, QApplication.clipboard().text())
        window.close()

    def test_diagnostic_copy_does_not_duplicate_technical_lines(self):
        window = MainWindow()
        status = "synthetic status line"
        diagnostic = "synthetic technical failure"
        window._append_log(status)
        window._on_stderr_line(diagnostic)
        window.diagnostics.copy_diagnostics()
        copied = QApplication.clipboard().text()
        self.assertIn(status, copied)
        self.assertEqual(copied.count(diagnostic), 1)
        window.close()

    def test_repeat_run_reset_clears_stale_state_and_restores_ready_view(self):
        window = MainWindow()
        window.json_path = Path("old.json")
        window.md_path = Path("old.md")
        window.completed = True
        window.no_speech = True
        window.error_code = GPU_OUT_OF_MEMORY
        window.error_message = "stale message"
        window.source_duration_sec = 123.0
        window._append_log("stale log")
        window.diagnostics.details_toggle.setChecked(True)
        window._prepare_another_run()
        self.assertIsNone(window.json_path)
        self.assertIsNone(window.md_path)
        self.assertFalse(window.completed)
        self.assertFalse(window.no_speech)
        self.assertIsNone(window.error_code)
        self.assertEqual(window.error_message, "")
        self.assertIsNone(window.source_duration_sec)
        self.assertEqual(window.diagnostics.log.toPlainText(), "")
        self.assertFalse(window.diagnostics.details_toggle.isChecked())
        self.assertIs(window.pages.currentWidget(), window.ready_page)
        window.close()

    def test_advanced_settings_default_to_existing_cli_behavior(self):
        window = MainWindow()
        page = window.ready_page
        self.assertEqual(page.language_combo.currentData(), "ru")
        self.assertEqual(page.device_combo.currentData(), "auto")
        self.assertFalse(page.words_checkbox.isChecked())
        self.assertEqual(page.group_sec_spin.value(), 120)
        self.assertTrue(page.raw_checkbox.isChecked())
        self.assertEqual(page.options, {
            "language": "ru", "device": "auto", "words": False,
            "group_sec": 120, "no_raw": False,
        })
        self.assertFalse(page.advanced_panel.isVisible())
        self.assertEqual(page.language_combo.count(), 22)
        from ui.ready_page import LANGUAGE_KEYS
        self.assertEqual({page.language_combo.itemData(i)
                          for i in range(page.language_combo.count())},
                         {code for code, _key in LANGUAGE_KEYS})
        window.close()

    def test_file_selection_shows_compact_filename_and_rejects_text_results(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "lecture one.wav"
            audio.touch()
            transcript = Path(directory) / "lecture.md"
            transcript.touch()
            window = MainWindow()
            page = window.ready_page
            self.assertTrue(page.set_selected_file(str(audio)))
            self.assertIn(audio.name, page.selected_file_label.text())
            self.assertEqual(page.selected_source, audio)
            self.assertFalse(page.drop_target.isHidden())
            self.assertEqual(page.drop_target.title.text(),
                             GUI_MESSAGES["drop_another_prompt"])
            self.assertFalse(page.choose_another_btn.isHidden())
            self.assertFalse(page.set_selected_file(str(transcript)))
            self.assertEqual(page.status.text(), ERROR_MESSAGES[INVALID_INPUT_TYPE])
            window.close()

    def test_browse_button_selects_file_returned_by_dialog(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "browse.wav"
            source.touch()
            window = MainWindow()
            with patch("ui.ready_page.QFileDialog.getOpenFileName",
                       return_value=(str(source), "")):
                window.ready_page.browse_btn.click()
            self.assertEqual(window.ready_page.browse_btn.text(), GUI_MESSAGES["browse"])
            self.assertEqual(window.ready_page.selected_source, source)
            self.assertIn(source.name, window.ready_page.selected_file_label.text())
            window.close()

    def test_drop_replaces_selected_file_after_returning_to_ready_page(self):
        from PyQt6.QtCore import QMimeData, QPointF, QUrl
        from PyQt6.QtGui import QDropEvent

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.wav"
            second = Path(directory) / "second.wav"
            first.touch()
            second.touch()
            window = MainWindow()
            self.assertTrue(window.ready_page.set_selected_file(str(first)))
            window._prepare_another_run()
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(second))])
            drop = QDropEvent(
                QPointF(window.ready_page.drop_target.rect().center()), Qt.DropAction.CopyAction,
                mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            window.ready_page.drop_target.dropEvent(drop)
            self.assertTrue(drop.isAccepted())
            self.assertEqual(window.ready_page.selected_source, second)
            self.assertIn(second.name, window.ready_page.selected_file_label.text())
            window.close()

    def test_result_state_prioritizes_readable_text_and_supports_new_run(self):
        window = MainWindow()
        window.json_path = Path("result.json")
        window.md_path = Path("result.md")
        window.source_duration_sec = 49
        window.completed = True
        window._show_result()
        self.assertIs(window.pages.currentWidget(), window.result_page)
        self.assertEqual(window.result_page.open_md_btn.text(),
                         RESULT_MESSAGES["open_text"])
        self.assertTrue(window.result_page.open_md_btn.isEnabled())
        self.assertTrue(window.result_page.new_run_btn.isEnabled())
        self.assertEqual(window.result_page.result_summary.text(),
                         RESULT_MESSAGES["duration_summary"].format(
                             duration=format_duration(49)) +
                         RESULT_MESSAGES["elapsed_summary"].format(
                             duration=format_duration(0)))
        window.close()

    def test_runner_forwards_selected_processing_options(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            source = Path(directory) / "input.wav"
            source.touch()
            runner = TranscriptionRunner()
            runner.start(worker, source, "fr", device="cuda", words=True,
                         group_sec=90, no_raw=True)
            self.assertEqual(runner.process.arguments(), [
                "-u", str(worker), str(source), "--model", "gigaam",
                "--language", "fr", "--device", "cuda", "--group-sec", "90",
                "--words", "--no-raw", "--events",
            ])
            runner.stop()

    def test_selected_model_reaches_the_child_process(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            source = Path(directory) / "input.wav"
            source.touch()
            window = MainWindow()
            window.ready_page.set_models([
                {"name": "gigaam", "languages": [["ru", "Русский"]]},
                {"name": "whisper", "languages": [["ru", "Русский"]]},
            ])
            window.ready_page.set_selected_file(str(source))
            window.ready_page.model_combo.setCurrentIndex(1)
            with patch("gui.STT_SCRIPT", worker):
                window.start()
            self.addCleanup(window.close)
            self.assertEqual(window.runner.process.arguments()[3:5],
                             ["--model", "whisper"])
            window.runner.stop()

    def test_long_recording_eta_uses_observed_batch_speed(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "source", "duration_sec": 18504,
                          "message": "source"})
        window._on_event({"v": 1, "event": "device", "device": "cuda", "message": "cuda"})
        window._on_event({"v": 1, "event": "stage", "stage": "recognizing",
                          "message": "synthetic stage wording"})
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
        page = window.processing_page
        self.assertEqual(page.progress.maximum(), 100)
        self.assertEqual(page.progress.value(), 50)
        self.assertEqual(page.stage_title.text(),
                         PROCESSING_MESSAGES["recognition_title"])
        self.assertEqual(page.progress.format(),
                         PROCESSING_MESSAGES["recognition_progress_format"])
        self.assertEqual(page.stage_description.text(),
                         PROCESSING_MESSAGES["processed_audio"].format(
                             estimate=PROCESSING_MESSAGES["eta"].format(
                                 duration=format_duration(25)),
                             processed=format_duration(5000),
                             total=format_duration(10000)))
        window.close()

    def test_fragmented_events_and_stderr(self):
        window = MainWindow()
        json_path = "/tmp/result ☃.json"
        md_path = "/tmp/result ☃.md"
        events = [
            {"v": 1, "event": "device", "device": "cuda", "message": "synthetic device event"},
            {"v": 1, "event": "completed", "message": "synthetic completion event",
             "json_path": json_path, "md_path": md_path,
             "elapsed_sec": 1.0},
        ]
        data = "\n".join(json.dumps(e, ensure_ascii=False) for e in events).encode()
        for byte in data:
            window.runner.consume_stdout(bytes([byte]))
        window.runner.consume_stdout(b"", final=True)
        diagnostic = "synthetic model diagnostic"
        window.runner.consume_stderr(diagnostic.encode(), final=True)
        self.assertTrue(window.completed)
        self.assertEqual(window.json_path.as_posix(), json_path)
        self.assertIn(diagnostic, window.diagnostics.technical_log.toPlainText())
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

    def test_unsupported_protocol_version_is_diagnostic(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(b'{"v":2,"event":"log","message":"future"}\n')
        self.assertEqual(received, [])
        self.assertEqual(len(invalid), 1)

    def test_missing_event_kind_is_diagnostic(self):
        runner = TranscriptionRunner()
        invalid = []
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(b'{"v":1,"message":"missing kind"}\n')
        self.assertEqual(len(invalid), 1)

    def test_models_event_is_recognised_with_nested_languages(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        event = {"v": 1, "event": "models", "message": "Доступные модели",
                 "models": [{"name": "gigaam",
                             "languages": [["ru", "Русский"]]}]}
        runner.consume_stdout(
            (json.dumps(event, ensure_ascii=False) + "\n").encode())
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["models"][0]["name"], "gigaam")
        self.assertEqual(invalid, [])

    def test_malformed_models_event_does_not_reach_the_gui(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"models","message":"m","models":[{"languages":1}]}\n'
            b'{"v":1,"event":"models","message":"m","models":"gigaam"}\n'
        )
        self.assertEqual(received, [])
        self.assertEqual(len(invalid), 2)

    def test_model_selector_appears_for_two_models_and_hides_for_one(self):
        window = MainWindow()
        page = window.ready_page
        self.assertTrue(page.model_combo.isHidden())
        self.assertTrue(page.model_label.isHidden())
        window._on_event(self._models_event(["gigaam", "whisper"]))
        self.assertFalse(page.model_combo.isHidden())
        self.assertEqual(page.model_combo.count(), 2)
        self.assertEqual(page.model_combo.currentData(), "gigaam")
        window._on_event(self._models_event(["gigaam"]))
        self.assertTrue(page.model_combo.isHidden())
        self.assertEqual(page.model_combo.count(), 1)
        window.close()

    def test_language_combo_is_rebuilt_from_the_selected_model(self):
        window = MainWindow()
        page = window.ready_page
        self.assertEqual(page.language_combo.count(), 22)
        window._on_event(self._models_event(["gigaam", "whisper"]))
        page.model_combo.setCurrentIndex(1)
        whisper_codes = [page.language_combo.itemData(i)
                         for i in range(page.language_combo.count())]
        self.assertEqual(len(whisper_codes), len(whisper.LANGUAGES))
        self.assertIn("ja", whisper_codes)
        self.assertEqual(page.language_combo.currentData(), "ru")
        page.model_combo.setCurrentIndex(0)
        gigaam_codes = [page.language_combo.itemData(i)
                        for i in range(page.language_combo.count())]
        self.assertEqual(len(gigaam_codes), 22)
        self.assertIn("tt", gigaam_codes)
        window.close()

    def test_model_listing_uses_its_own_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            runner = TranscriptionRunner()
            runner.start_list_models(worker)
            self.assertEqual(runner.process.arguments(), [
                "-u", str(worker), "--list-models", "--events",
            ])
            runner.stop()

    def test_model_discovery_starts_the_listing_process(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            window = MainWindow()
            window.start_model_discovery(worker)
            self.assertEqual(window.model_lister.process.arguments(), [
                "-u", str(worker), "--list-models", "--events",
            ])
            window.close()

    def test_model_listing_events_reach_the_ready_page(self):
        window = MainWindow()
        event = self._models_event(["gigaam", "whisper"])
        window.model_lister.consume_stdout(
            (json.dumps(event, ensure_ascii=False) + "\n").encode())
        self.assertFalse(window.ready_page.model_combo.isHidden())
        self.assertEqual(window.ready_page.model_combo.count(), 2)
        window.close()

    @staticmethod
    def _models_event(names):
        languages = {
            "gigaam": [list(pair) for pair in gigaam.LANGUAGES],
            "whisper": [list(pair) for pair in whisper.LANGUAGES],
        }
        return {"v": 1, "event": "models", "message": "Доступные модели",
                "models": [{"name": name, "languages": languages[name]}
                           for name in names]}

    def test_wrong_event_field_types_are_rejected(self):
        runner = TranscriptionRunner()
        invalid = []
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"inference_progress","message":"x",'
            b'"processed_segments":"2","total_segments":3,\n'
        )
        self.assertEqual(len(invalid), 1)

    def test_empty_error_code_is_rejected_as_invalid_event(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"error","message":"failure","code":""}\n')
        self.assertEqual(received, [])
        self.assertEqual(len(invalid), 1)

    def test_legacy_error_without_code_remains_a_valid_event(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        message = "synthetic legacy error detail"
        runner.consume_stdout((json.dumps({"v": 1, "event": "error",
                                           "message": message}) + "\n").encode())
        self.assertEqual(received[0]["message"], message)
        self.assertEqual(invalid, [])

    def test_non_string_warning_code_is_rejected_as_invalid_event(self):
        runner = TranscriptionRunner()
        received = []
        invalid = []
        runner.event_received.connect(received.append)
        runner.invalid_event.connect(invalid.append)
        runner.consume_stdout(
            b'{"v":1,"event":"warning","message":"warning","code":42}\n')
        self.assertEqual(received, [])
        self.assertEqual(len(invalid), 1)

    def test_warning_explanation_is_not_repeated(self):
        window = MainWindow()
        line = b"cache-system uses symlinks by default\n"
        window.runner.consume_stderr(line + line)
        self.assertEqual(window.diagnostics.log.toPlainText().count(
            REPORTING_MESSAGES["symlink_warning"]), 1)
        self.assertNotIn("cache-system", window.diagnostics.log.toPlainText())
        self.assertEqual(window.diagnostics.technical_log.toPlainText().count("cache-system"), 2)
        window.close()

    def test_download_uses_real_bytes_and_does_not_tick_forward(self):
        window = MainWindow()
        window._on_event({"v": 1, "event": "download_progress", "file": "weights",
                          "downloaded_bytes": 25_000_000, "total_bytes": 100_000_000,
                          "bytes_per_sec": 1_000_000})
        window._tick()
        page = window.processing_page
        self.assertEqual(page.progress.value(), 25)
        self.assertIn(format_download({"file": "weights", "downloaded_bytes": 25_000_000,
                                      "total_bytes": 100_000_000,
                                      "bytes_per_sec": 1_000_000}),
                      page.stage_description.text())
        self.assertEqual(page.stage_title.text(),
                         PROCESSING_MESSAGES["download_title"])
        window._on_event({"v": 1, "event": "stage", "stage": "model_loading",
                           "message": "synthetic model loading"})
        window._tick()
        self.assertIsNone(window.download_event)
        self.assertEqual(window.processing_page.progress.maximum(), 0)
        window.close()

    def test_download_unknown_size_has_no_percentage(self):
        window = MainWindow()
        event = {"v": 1, "event": "download_progress", "file": "weights",
                 "downloaded_bytes": 100, "total_bytes": None,
                 "bytes_per_sec": 0}
        window._on_event(event)
        self.assertEqual(window.processing_page.progress.maximum(), 0)
        self.assertEqual(window.ready_page.status.text(), format_download(event))
        window.close()

    def _start_worker(self, directory, script):
        worker = Path(directory) / "worker.py"
        worker.write_text(script, encoding="utf-8")
        source = Path(directory) / "input.wav"
        source.touch()
        window = MainWindow()
        self.assertTrue(window.ready_page.set_selected_file(str(source)))
        with patch("gui.STT_SCRIPT", worker):
            window.start()
        self.addCleanup(window.close)
        return window

    def test_output_arrives_before_process_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            message = "synthetic stream event"
            window = self._start_worker(directory, f'''
import json, time
print(json.dumps({{"v": 1, "event": "log", "message": {message!r}}}), flush=True)
time.sleep(0.5)
print(json.dumps({{"v": 1, "event": "completed", "message": "done",
                  "json_path": "result.json", "md_path": "result.md",
                  "elapsed_sec": 0.5}}), flush=True)
''')
            output = QSignalSpy(window.runner.process.readyReadStandardOutput)
            finished = QSignalSpy(window.runner.process.finished)
            self.assertTrue(output.wait(5000))
            self.assertIn(message, window.diagnostics.log.toPlainText())
            self.assertEqual(len(finished), 0)
            self.assertFalse(window.ready_page.start_btn.isEnabled())
            self.assertTrue(finished.wait(5000))
            self.assertTrue(window.completed)
            self.assertTrue(window.ready_page.start_btn.isEnabled())
            self.assertEqual(window.processing_page.progress.value(), 100)

    def test_start_passes_gui_settings_and_switches_to_processing_page(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lecture.wav"
            source.touch()
            window = MainWindow()
            page = window.ready_page
            page.set_selected_file(str(source))
            page.language_combo.setCurrentIndex(page.language_combo.findData("fr"))
            page.device_combo.setCurrentIndex(page.device_combo.findData("cuda"))
            page.words_checkbox.setChecked(True)
            page.group_sec_spin.setValue(90)
            page.raw_checkbox.setChecked(False)
            with patch("gui.STT_SCRIPT", Path(directory) / "fake-stt.py"):
                window.start()
            self.addCleanup(window.close)
            self.assertIs(window.pages.currentWidget(), window.processing_page)
            self.assertEqual(window.runner.process.arguments()[-9:-1], [
                "--language", "fr", "--device", "cuda", "--group-sec", "90",
                "--words", "--no-raw",
            ])
            window.runner.stop()

    def test_start_revalidates_selected_file_before_launch(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("gui.QMessageBox.warning") as warning:
            source = Path(directory) / "removed.wav"
            source.touch()
            window = MainWindow()
            self.assertTrue(window.ready_page.set_selected_file(str(source)))
            source.unlink()
            with patch.object(window.runner, "start") as runner_start:
                window.start()
            runner_start.assert_not_called()
            warning.assert_called_once()
            self.assertEqual(warning.call_args.args[2],
                             ERROR_MESSAGES[INPUT_NOT_FOUND].format(path=source))
            self.assertIs(window.pages.currentWidget(), window.ready_page)
            window.close()

    def test_drop_area_accepts_supported_existing_files(self):
        from PyQt6.QtCore import QMimeData, QUrl
        from PyQt6.QtGui import QDragEnterEvent, QDropEvent
        from PyQt6.QtCore import QPointF

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dropped.wav"
            source.touch()
            window = MainWindow()
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(source))])
            enter = QDragEnterEvent(
                window.ready_page.drop_target.rect().center(), Qt.DropAction.CopyAction, mime,
                Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            window.ready_page.drop_target.dragEnterEvent(enter)
            self.assertTrue(enter.isAccepted())
            drop = QDropEvent(
                QPointF(window.ready_page.drop_target.rect().center()), Qt.DropAction.CopyAction,
                mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            window.ready_page.drop_target.dropEvent(drop)
            self.assertTrue(drop.isAccepted())
            self.assertEqual(window.ready_page.selected_source, source)
            window.close()

    def test_cancel_does_not_show_error_dialog(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("gui.QMessageBox.critical") as critical:
            window = self._start_worker(directory, "import time; time.sleep(30)")
            started = QSignalSpy(window.runner.process.started)
            finished = QSignalSpy(window.runner.process.finished)
            self.assertTrue(started.wait(5000))
            window.cancel()
            self.assertFalse(window.ready_page.start_btn.isEnabled())
            self.assertTrue(finished.wait(5000))
            self.assertFalse(critical.called)
            self.assertEqual(window.processing_page.stage_title.text(),
                             GUI_MESSAGES["cancelled_title"])
            self.assertTrue(window.ready_page.start_btn.isEnabled())

    def test_stderr_is_in_inline_error_and_details(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("gui.QMessageBox.critical") as critical:
            diagnostic = "synthetic model failure"
            window = self._start_worker(directory,
                                        f'import sys; print({diagnostic!r}, file=sys.stderr); sys.exit(1)')
            finished = QSignalSpy(window.runner.process.finished)
            self.assertTrue(finished.wait(5000))
            self.assertFalse(critical.called)
            self.assertIn(GUI_MESSAGES["details"],
                          window.result_page.result_summary.text())
            self.assertIn(diagnostic, window.diagnostics.technical_log.toPlainText())
        self.assertEqual(window.processing_page.progress.value(), 0)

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

    def test_runner_reports_a_system_killed_child_as_crashed(self):
        # The OOM killer does exactly this: SIGKILL, no error event, exit
        # status CrashExit. Cancellation is a separate path (runner.cancel).
        with tempfile.TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("import time; time.sleep(30)", encoding="utf-8")
            runner = TranscriptionRunner()
            runner.start(worker, Path(directory) / "input.wav", "ru")
            started = QSignalSpy(runner.process.started)
            finished = QSignalSpy(runner.finished)
            self.assertTrue(started.wait(5000))

            runner.process.kill()

            self.assertTrue(finished.wait(5000))
            self.assertFalse(finished[0][1])
            self.assertTrue(finished[0][2])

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
            self.assertTrue(window.ready_page.set_selected_file(str(source)))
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
