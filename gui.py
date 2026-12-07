#!/usr/bin/env python3
"""PyQt6 Widgets front-end for the local transcription CLI."""

import sys
import time
from pathlib import Path

from PyQt6.QtCore import QUrl, QTimer, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from stt_app.reporting import (InferenceEta, explain_download_warning,
                               format_download)
from stt_app.transcription_runner import TranscriptionRunner
from stt_app.errors import (
    ERROR_MESSAGES, NO_SPEECH, PROCESS_FAILED, PROCESS_START_FAILED,
)
from stt_app.ready_page import ReadyPage
from stt_app.processing_page import ProcessingPage
from stt_app.result_page import ResultPage

STT_SCRIPT = Path(__file__).resolve().parent / "stt.py"


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Транскрибация аудио и видео")
        self.setMinimumSize(580, 480)
        self.resize(760, 620)

        self.runner = TranscriptionRunner(self)
        self.runner.event_received.connect(self._on_event)
        self.runner.invalid_event.connect(self._on_invalid_event)
        self.runner.stderr_line.connect(self._on_stderr_line)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed_to_start.connect(self._on_proc_error)
        self.runner.process_error.connect(self._on_runtime_process_error)

        self.output_lines: list[str] = []
        self.warning_explanations: set[str] = set()
        self.json_path: Path | None = None
        self.md_path: Path | None = None
        self.started_at = 0.0
        self.source_duration_sec: float | None = None
        self.last_message_at = 0.0
        self.stage_message = "Выберите файл и нажмите «Распознать»."
        self.completed = False
        self.no_speech = False
        self.inference_eta = InferenceEta()
        self.inference_state: dict | None = None
        self.download_event: dict | None = None
        self.last_download_log_at = 0.0
        self.last_download_file = ""
        self.waiting_notice_shown = False
        self.last_error = ""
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

        self.title = QLabel("Транскрибация записи")
        self.title.setObjectName("pageTitle")
        self.title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.subtitle = QLabel("Аудио и видео обрабатываются на этом компьютере.")
        self.subtitle.setWordWrap(True)
        root.addWidget(self.title)
        root.addWidget(self.subtitle)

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

        self.details_toggle = QToolButton()
        self.details_toggle.setText("Подробности")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.details_toggle.toggled.connect(self._toggle_details)
        self.details_panel = QWidget()
        details_layout = QVBoxLayout(self.details_panel)
        details_layout.setContentsMargins(0, 0, 0, 0)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setPlaceholderText("Сообщения о ходе обработки…")
        self.technical_log = QPlainTextEdit()
        self.technical_log.setReadOnly(True)
        self.technical_log.setMaximumBlockCount(500)
        self.technical_log.setPlaceholderText("Техническая диагностика…")
        self.copy_diagnostics_btn = QPushButton("Скопировать диагностику")
        self.copy_diagnostics_btn.clicked.connect(self._copy_diagnostics)
        details_layout.addWidget(self.log)
        details_layout.addWidget(self.technical_log)
        details_layout.addWidget(self.copy_diagnostics_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self.details_panel.hide()
        root.addWidget(self.details_toggle)
        root.addWidget(self.details_panel)

    def _toggle_details(self, expanded):
        self.details_panel.setVisible(expanded)
        self.details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    def _copy_diagnostics(self):
        text = "\n".join(self.output_lines)
        technical = self.technical_log.toPlainText()
        if technical:
            text += ("\n" if text else "") + technical
        QApplication.clipboard().setText(text)
        self._append_log("Диагностика скопирована в буфер обмена.")

    def start(self) -> None:
        source = self.ready_page.selected_source
        if source is None or not source.is_file():
            message = (f"Файл не найден: {source}" if source is not None
                       else "Выберите аудио- или видеофайл.")
            QMessageBox.warning(self, "Неверный файл",
                                message)
            return

        self._reset_run_state()
        self.processing_page.processing_file_label.setText(source.name)
        self.processing_page.show_stage(
            "Подготовка записи", "Проверяем файл и готовим модель.")
        self.pages.setCurrentWidget(self.processing_page)
        self._set_running(True)
        self.started_at = self.last_message_at = time.monotonic()
        self.stage_message = "Подготовка записи"
        self.timer.start()
        self.runner.start(STT_SCRIPT, source, **self.ready_page.options)

    def _reset_run_state(self):
        self.result_page.reset()
        self.log.clear()
        self.technical_log.clear()
        self.details_toggle.setText("Подробности")
        self.details_toggle.setChecked(False)
        self.warning_explanations.clear()
        self.output_lines = []
        self.json_path = self.md_path = None
        self.source_duration_sec = None
        self.completed = False
        self.no_speech = False
        self.last_error = ""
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
        self.processing_page.show_stage("Обработка отменена",
            "Частичный результат не сохраняется. Можно выбрать другую запись.")

    def _append_log(self, message: str) -> None:
        self.last_message_at = time.monotonic()
        self.output_lines.append(message)
        self.output_lines = self.output_lines[-100:]
        self.log.appendPlainText(message)

    def _on_invalid_event(self, line: str) -> None:
        self._append_log(f"Некорректное событие процесса: {line}")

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
        self.ready_page.status.setText(text)
        total = event["total_bytes"]
        description = (
            "При первой необходимости скачивается около 1,6 ГБ файлов модели, "
            "которые останутся в локальном кэше. При полном кэше можно работать "
            "без интернета. Аудиофайл никуда не отправляется. " + text)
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
            "Анализ записи завершён. Начинаем распознавание.")

    def _handle_inference_progress(self, event):
        self.last_message_at = time.monotonic()
        self.inference_state = self.inference_eta.update(event, time.monotonic())
        if self.inference_state is None:
            return
        state = self.inference_state
        self.processing_page.show_inference(state)
        self.ready_page.status.setText(
            self.processing_page.stage_description.text())

    def _handle_stage(self, event):
        self.download_event = None
        self.stage_message = event["message"]
        stage = event["stage"]
        messages = {
            "preparing": ("Проверка записи", "Проверяем звуковую дорожку."),
            "initializing": ("Подготовка распознавания", "Готовим необходимые библиотеки."),
            "model_cache": ("Проверка локальной модели", "Ищем модель в локальном кэше."),
            "model_downloading": ("Подготовка модели", "Загружаем недостающие файлы модели."),
            "model_loading": ("Загрузка модели в память", "Модель загружена; это может занять некоторое время."),
            "recognizing": ("Поиск речи в записи", "Определяем речевые фрагменты. На этом этапе процент пока недоступен."),
            "saving": ("Сохранение результатов", "Записываем JSON и Markdown рядом с исходной записью."),
        }
        title, description = messages.get(stage, (self.stage_message, "Обработка продолжается."))
        self.processing_page.show_stage(title, description)
        self.ready_page.status.setText(description)
        if stage == "recognizing":
            self.inference_state = None
            self.inference_eta = InferenceEta()

    def _on_stderr_line(self, line: str) -> None:
        self.technical_log.appendPlainText(line)
        self.details_toggle.setText("Подробности (есть диагностика)")
        self.output_lines.append(line)
        self.output_lines = self.output_lines[-100:]
        self.last_message_at = time.monotonic()
        explanation = explain_download_warning(line)
        if explanation and explanation not in self.warning_explanations:
            self.warning_explanations.add(explanation)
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
        self.last_error = message
        self.result_page.show_error(message, code)
        self.details_toggle.setChecked(True)
        self.pages.setCurrentWidget(self.result_page)

    def _retry_on_cpu(self):
        self.ready_page.device_combo.setCurrentIndex(
            self.ready_page.device_combo.findData("cpu"))
        self._prepare_another_run()
        self.start()

    def _retry_download(self):
        self._prepare_another_run()
        self.start()

    def _on_finished(self, code: int, cancelled: bool) -> None:
        self.timer.stop()
        self._set_running(False)
        self.processing_page.finish_progress()
        if cancelled:
            self.pages.setCurrentWidget(self.ready_page)
            self.ready_page.status.setText(
                "Обработка отменена. Частичный результат не сохраняется.")
            self.processing_page.stage_description.setText(
                self.ready_page.status.text())
            return
        if code != 0 or not self.completed:
            message = self.error_message or ERROR_MESSAGES[PROCESS_FAILED]
            self._show_error(message, self.error_code or PROCESS_FAILED)
            self.details_toggle.setChecked(True)
            return
        self.processing_page.finish_progress(success=True)
        self._show_result()

    def _on_proc_error(self) -> None:
        self.timer.stop()
        self._set_running(False)
        self._show_error(ERROR_MESSAGES[PROCESS_START_FAILED], PROCESS_START_FAILED)
        self.details_toggle.setChecked(True)

    def _on_runtime_process_error(self, error: str) -> None:
        self._on_stderr_line(f"Ошибка процесса QProcess: {error}")

    def _set_running(self, running: bool) -> None:
        self.ready_page.set_running(running)
        self.processing_page.set_running(running)

    def _prepare_another_run(self):
        self._reset_run_state()
        self.pages.setCurrentWidget(self.ready_page)
        self.ready_page.status.setText("Выберите запись или перетащите её в окно.")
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
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
