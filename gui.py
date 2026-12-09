#!/usr/bin/env python3
"""PyQt6 Widgets front-end for the local transcription CLI."""

import sys
import time
from pathlib import Path

from PyQt6.QtCore import QUrl, QTimer
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from core.reporting import (InferenceEta, explain_download_warning,
                            format_download)
from ui.transcription_runner import TranscriptionRunner
from core.errors import (
    ERROR_MESSAGES, INPUT_NOT_FOUND, NO_SPEECH,
    PROCESS_FAILED, PROCESS_KILLED, PROCESS_START_FAILED,
)
from ui.ready_page import ReadyPage
from ui.processing_page import ProcessingPage
from ui.result_page import ResultPage
from ui.diagnostics_panel import DiagnosticsPanel
from core.messages import GUI_MESSAGES, STAGE_MESSAGES

STT_SCRIPT = Path(__file__).resolve().parent / "stt.py"


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(GUI_MESSAGES["window_title"])
        self.setMinimumSize(580, 480)
        self.resize(760, 620)

        self.runner = TranscriptionRunner(self)
        self.runner.event_received.connect(self._on_event)
        self.runner.invalid_event.connect(self._on_invalid_event)
        self.runner.stderr_line.connect(self._on_stderr_line)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed_to_start.connect(self._on_proc_error)
        self.runner.process_error.connect(self._on_runtime_process_error)

        # A second, short-lived child that only reports which models are usable.
        # Its failures are silent: the GUI simply keeps the single-model view.
        self.model_lister = TranscriptionRunner(self)
        self.model_lister.event_received.connect(self._on_lister_event)

        self.json_path: Path | None = None
        self.md_path: Path | None = None
        self.started_at = 0.0
        self.source_duration_sec: float | None = None
        self.last_message_at = 0.0
        self.completed = False
        self.no_speech = False
        self.inference_eta = InferenceEta()
        self.inference_state: dict | None = None
        self.download_event: dict | None = None
        self.last_download_log_at = 0.0
        self.last_download_file = ""
        self.waiting_notice_shown = False
        self.error_code: str | None = None
        self.error_message = ""

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(16)

        title = QLabel(GUI_MESSAGES["header_title"])
        title.setObjectName("pageTitle")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        subtitle = QLabel(GUI_MESSAGES["header_subtitle"])
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        self.pages = QStackedWidget()
        root.addWidget(self.pages, stretch=1)
        self.ready_page = ReadyPage()
        self.ready_page.start_requested.connect(self.start)
        self.pages.addWidget(self.ready_page)
        self.processing_page = ProcessingPage()
        self.processing_page.cancel_requested.connect(self.cancel)
        self.pages.addWidget(self.processing_page)
        self.result_page = ResultPage()
        self.result_page.open_markdown_requested.connect(
            lambda: self._open(self.md_path))
        self.result_page.open_json_requested.connect(
            lambda: self._open(self.json_path))
        self.result_page.open_folder_requested.connect(self._show_in_folder)
        self.result_page.new_run_requested.connect(self._prepare_another_run)
        self.result_page.retry_cpu_requested.connect(self._retry_on_cpu)
        self.result_page.retry_download_requested.connect(self._retry_download)
        self.pages.addWidget(self.result_page)
        self.result_page.reset()

        self.diagnostics = DiagnosticsPanel()
        root.addWidget(self.diagnostics)

    def start(self) -> None:
        source = self.ready_page.selected_source
        if source is None or not source.is_file():
            message = (ERROR_MESSAGES[INPUT_NOT_FOUND].format(path=source)
                       if source is not None else GUI_MESSAGES["select_media"])
            QMessageBox.warning(self, GUI_MESSAGES["invalid_file_title"],
                                message)
            return

        self._reset_run_state()
        self.processing_page.set_source_name(source.name)
        self.processing_page.show_stage(
            GUI_MESSAGES["prepare_recording_title"],
            GUI_MESSAGES["prepare_recording_description"])
        self.pages.setCurrentWidget(self.processing_page)
        self._set_running(True)
        self.started_at = self.last_message_at = time.monotonic()
        self.timer.start()
        self.runner.start(
            STT_SCRIPT, source, model=self.ready_page.selected_model,
            **self.ready_page.options)

    def _reset_run_state(self):
        self.result_page.reset()
        self.diagnostics.clear()
        self.json_path = self.md_path = None
        self.source_duration_sec = None
        self.completed = False
        self.no_speech = False
        self.error_code = None
        self.error_message = ""
        self.inference_eta = InferenceEta()
        self.inference_state = None
        self.download_event = None
        self.last_download_log_at = 0.0
        self.last_download_file = ""
        self.waiting_notice_shown = False

    def cancel(self) -> None:
        self.timer.stop()
        self.runner.cancel()
        self.processing_page.set_running(False)
        self.processing_page.show_stage(
            GUI_MESSAGES["cancelled_title"], GUI_MESSAGES["cancelled_description"])

    def _append_log(self, message: str) -> None:
        self.last_message_at = time.monotonic()
        self.diagnostics.append_user(message)

    def _on_invalid_event(self, line: str) -> None:
        self._append_log(GUI_MESSAGES["invalid_event"].format(line=line))

    def _on_lister_event(self, event: dict) -> None:
        if event["event"] == "models":
            self.ready_page.set_models(event["models"])

    def start_model_discovery(self, script: Path = STT_SCRIPT) -> None:
        """Ask the CLI which models are usable so the selector can be built."""
        if self.model_lister.process is not None:
            self.model_lister.stop()
        self.model_lister.start_list_models(script)

    def _on_event(self, event: dict) -> None:
        kind = event["event"]
        if kind == "download_progress":
            self._handle_download(event)
        elif kind == "inference_total":
            self._handle_inference_total(event)
        elif kind == "inference_progress":
            self._handle_inference_progress(event)
        elif kind == "stage":
            self._handle_stage(event)
        elif kind == "completed":
            self._handle_completed(event)
        elif kind == "source":
            self.source_duration_sec = float(event["duration_sec"])
        elif kind == "models":
            self.ready_page.set_models(event["models"])
        elif kind == "warning":
            if event.get("code") == NO_SPEECH:
                self.no_speech = True
            self._append_log(event["message"])
        elif kind == "error":
            self.error_code = event.get("code", PROCESS_FAILED)
            self.error_message = event["message"]
            self._append_log(event["message"])
        elif kind not in ("source", "device"):
            self._append_log(event["message"])

    def _handle_completed(self, event):
        self.json_path = Path(event["json_path"])
        self.md_path = Path(event["md_path"])
        self.completed = True

    def _handle_download(self, event):
        self.download_event = event
        self.last_message_at = time.monotonic()
        text = format_download(event)
        self.ready_page.set_status(text)
        total = event["total_bytes"]
        description = (
            GUI_MESSAGES["download_privacy"].format(progress=text))
        self.processing_page.show_download(
            description, event["downloaded_bytes"], total)
        if (event["file"] != self.last_download_file or
                time.monotonic() - self.last_download_log_at >= 5):
            self._append_log(text)
            self.last_download_file = event["file"]
            self.last_download_log_at = time.monotonic()

    def _handle_inference_total(self, event):
        self.inference_state = {
            "processed": 0,
            "total": event["total_segments"],
            "processed_audio_sec": 0.0,
            "total_audio_sec": float(event["total_audio_sec"]),
            "eta_sec": None,
            "ready": False,
            "remaining": event["total_segments"],
        }
        self.processing_page.show_inference_total(
            GUI_MESSAGES["inference_started"])

    def _handle_inference_progress(self, event):
        self.last_message_at = time.monotonic()
        self.inference_state = self.inference_eta.update(event, time.monotonic())
        if self.inference_state is None:
            return
        state = self.inference_state
        description = self.processing_page.show_inference(state)
        self.ready_page.set_status(description)

    def _handle_stage(self, event):
        self.download_event = None
        stage = event["stage"]
        title, description = STAGE_MESSAGES.get(
            stage, (event["message"], GUI_MESSAGES["stage_fallback_description"]))
        self.processing_page.show_stage(title, description)
        self.ready_page.set_status(description)
        if stage == "recognizing":
            self.inference_state = None
            self.inference_eta = InferenceEta()

    def _on_stderr_line(self, line: str) -> None:
        self.diagnostics.append_technical(line)
        self.last_message_at = time.monotonic()
        explanation = explain_download_warning(line)
        if explanation and self.diagnostics.add_warning_explanation(explanation):
            self._append_log(explanation)

    def _tick(self) -> None:
        elapsed = time.monotonic() - self.started_at
        self.processing_page.set_elapsed(elapsed)
        if (self.download_event is not None and
                time.monotonic() - self.last_message_at >= 10 and
                not self.waiting_notice_shown):
            self.processing_page.show_waiting_notice()
            self.waiting_notice_shown = True

    def _show_result(self):
        elapsed = time.monotonic() - self.started_at if self.started_at else 0
        self.result_page.show_success(
            self.source_duration_sec, elapsed, self.no_speech)
        self.result_page.set_output_actions_enabled(
            self.md_path is not None and not self.no_speech,
            self.json_path is not None)
        self.pages.setCurrentWidget(self.result_page)

    def _show_error(self, message, code=None):
        self.result_page.show_error(message, code)
        self.diagnostics.details_toggle.setChecked(True)
        self.pages.setCurrentWidget(self.result_page)

    def _retry_on_cpu(self):
        self.ready_page.select_device("cpu")
        self._prepare_another_run()
        self.start()

    def _retry_download(self):
        self._prepare_another_run()
        self.start()

    def _on_finished(self, code: int, cancelled: bool, crashed: bool) -> None:
        self.timer.stop()
        self._set_running(False)
        self.processing_page.finish_progress()
        if cancelled:
            self.pages.setCurrentWidget(self.ready_page)
            cancelled_message = GUI_MESSAGES["cancelled_summary"]
            self.ready_page.set_status(cancelled_message)
            self.processing_page.show_stage(
                GUI_MESSAGES["cancelled_title"], cancelled_message)
            return
        if code != 0 or not self.completed:
            # A crashed child with no error event behind it means an external
            # SIGKILL (the OOM killer): a Python failure always exits with a
            # normal status after emitting its error event first.
            if crashed and self.error_code is None:
                self._show_error(ERROR_MESSAGES[PROCESS_KILLED], PROCESS_KILLED)
                return
            message = self.error_message or ERROR_MESSAGES[PROCESS_FAILED]
            self._show_error(message, self.error_code or PROCESS_FAILED)
            return
        self.processing_page.finish_progress(success=True)
        self._show_result()

    def _on_proc_error(self) -> None:
        self.timer.stop()
        self._set_running(False)
        self._show_error(ERROR_MESSAGES[PROCESS_START_FAILED], PROCESS_START_FAILED)

    def _on_runtime_process_error(self, error: str) -> None:
        self._on_stderr_line(GUI_MESSAGES["qprocess_error"].format(error=error))

    def _set_running(self, running: bool) -> None:
        self.ready_page.set_running(running)
        self.processing_page.set_running(running)

    def _prepare_another_run(self):
        self._reset_run_state()
        self.pages.setCurrentWidget(self.ready_page)
        self.ready_page.set_status(GUI_MESSAGES["ready_status"])
        self.processing_page.finish_progress()

    def _open(self, path: Path | None) -> None:
        if path and path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _show_in_folder(self) -> None:
        if self.json_path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.json_path.parent)))

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.runner.stop()
        self.model_lister.stop()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.start_model_discovery()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
