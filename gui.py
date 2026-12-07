#!/usr/bin/env python3
"""PyQt6 Widgets front-end for the local transcription CLI."""

import sys
import time
from pathlib import Path

from PyQt6.QtCore import QUrl, QTimer, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QStackedWidget, QToolButton, QVBoxLayout,
    QWidget,
)

from stt_app.reporting import (InferenceEta, explain_download_warning,
                               format_download, format_duration)
from stt_app.transcription_runner import TranscriptionRunner
from stt_app.errors import (
    ERROR_MESSAGES, GPU_OUT_OF_MEMORY, MODEL_DOWNLOAD_FAILED, NO_SPEECH,
    PROCESS_FAILED, PROCESS_START_FAILED,
)
from stt_app.ready_page import ReadyPage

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
        self._build_processing_page()
        self._build_result_page()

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

    def _build_processing_page(self):
        self.processing_page = QWidget()
        layout = QVBoxLayout(self.processing_page)
        layout.setContentsMargins(0, 20, 0, 0)
        layout.setSpacing(16)
        self.processing_file_label = QLabel()
        self.processing_file_label.setWordWrap(True)
        self.processing_file_label.setStyleSheet("font-weight: 600;")
        self.stage_title = QLabel("Подготовка")
        self.stage_title.setStyleSheet("font-size: 18px; font-weight: 600;")
        self.stage_description = QLabel()
        self.stage_description.setObjectName("stageDescription")
        self.stage_description.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setObjectName("mainProgress")
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(True)
        self.elapsed_label = QLabel("Прошло: 0 с")
        self.cancel_btn = QPushButton("Отменить")
        self.cancel_btn.clicked.connect(self.cancel)
        cancel_row = QHBoxLayout()
        cancel_row.addWidget(self.elapsed_label)
        cancel_row.addStretch(1)
        cancel_row.addWidget(self.cancel_btn)
        layout.addWidget(self.processing_file_label)
        layout.addSpacing(16)
        layout.addWidget(self.stage_title)
        layout.addWidget(self.stage_description)
        layout.addWidget(self.progress)
        layout.addLayout(cancel_row)
        layout.addStretch(1)
        self.pages.addWidget(self.processing_page)

    def _build_result_page(self):
        self.result_page = QWidget()
        layout = QVBoxLayout(self.result_page)
        layout.setContentsMargins(0, 24, 0, 0)
        layout.setSpacing(16)
        self.result_title = QLabel("Расшифровка готова")
        self.result_title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.result_summary = QLabel()
        self.result_summary.setWordWrap(True)
        self.open_md_btn = QPushButton("Открыть текст")
        self.open_md_btn.setDefault(True)
        self.open_md_btn.clicked.connect(lambda: self._open(self.md_path))
        self.open_dir_btn = QPushButton("Открыть папку")
        self.open_dir_btn.clicked.connect(self._show_in_folder)
        self.open_json_btn = QPushButton("Открыть JSON")
        self.open_json_btn.clicked.connect(lambda: self._open(self.json_path))
        self.new_run_btn = QPushButton("Расшифровать другую запись")
        self.new_run_btn.clicked.connect(self._prepare_another_run)
        self.retry_cpu_btn = QPushButton("Повторить на процессоре")
        self.retry_cpu_btn.clicked.connect(self._retry_on_cpu)
        self.retry_cpu_btn.hide()
        self.retry_download_btn = QPushButton("Повторить загрузку")
        self.retry_download_btn.clicked.connect(self._retry_download)
        self.retry_download_btn.hide()
        result_actions = QHBoxLayout()
        result_actions.addWidget(self.open_md_btn)
        result_actions.addWidget(self.open_dir_btn)
        result_actions.addWidget(self.open_json_btn)
        recovery_actions = QHBoxLayout()
        recovery_actions.addWidget(self.retry_cpu_btn)
        recovery_actions.addWidget(self.retry_download_btn)
        recovery_actions.addStretch(1)
        layout.addWidget(self.result_title)
        layout.addWidget(self.result_summary)
        layout.addLayout(result_actions)
        layout.addLayout(recovery_actions)
        layout.addStretch(1)
        layout.addWidget(self.new_run_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self.pages.addWidget(self.result_page)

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
        self.processing_file_label.setText(source.name)
        self.stage_title.setText("Подготовка записи")
        self.stage_description.setText("Проверяем файл и готовим модель.")
        self.progress.setRange(0, 0)
        self.pages.setCurrentWidget(self.processing_page)
        self.ready_page.set_running(True)
        self.started_at = self.last_message_at = time.monotonic()
        self.stage_message = "Подготовка записи"
        self.timer.start()
        self.runner.start(STT_SCRIPT, source, **self.ready_page.options)

    def _reset_run_state(self):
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
        self.retry_cpu_btn.hide()
        self.retry_download_btn.hide()

    def cancel(self) -> None:
        self.timer.stop()
        self.runner.cancel()
        self.cancel_btn.setEnabled(False)
        self.stage_title.setText("Обработка отменена")
        self.stage_description.setText(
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
        self.stage_title.setText("Скачивание модели")
        self.ready_page.status.setText(text)
        self.stage_description.setText(
            "При первой необходимости скачивается около 1,6 ГБ файлов модели, "
            "которые останутся в локальном кэше. При полном кэше можно работать "
            "без интернета. Аудиофайл никуда не отправляется. " + text)
        total = event["total_bytes"]
        if total:
            self.progress.setRange(0, 100)
            self.progress.setFormat("Скачивание текущего файла: %p%")
            self.progress.setValue(min(100, int(
                100 * event["downloaded_bytes"] / total)))
        else:
            self.progress.setRange(0, 0)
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
        self.progress.setRange(0, 100)
        self.progress.setFormat("Распознавание: %p%")
        self.progress.setValue(0)
        self.stage_title.setText("Распознавание речи")
        self.stage_description.setText("Анализ записи завершён. Начинаем распознавание.")

    def _handle_inference_progress(self, event):
        self.last_message_at = time.monotonic()
        self.inference_state = self.inference_eta.update(event, time.monotonic())
        if self.inference_state is None:
            return
        state = self.inference_state
        percent = (int(100 * state["processed_audio_sec"] / state["total_audio_sec"])
                   if state["total_audio_sec"] > 0 else 0)
        self.progress.setRange(0, 100)
        self.progress.setValue(min(99, percent))
        self.progress.setFormat("Распознавание речи: %p%")
        if state["remaining"] == 0:
            estimate = "Распознавание завершено; сохраняем результаты."
        elif state["ready"]:
            estimate = f"Осталось примерно {format_duration(state['eta_sec'])}."
        else:
            estimate = "Остаток уточнится после следующих пакетов."
        self.stage_title.setText("Распознавание речи")
        self.stage_description.setText(
            f"{estimate}\nОбработано речи: "
            f"{format_duration(state['processed_audio_sec'])} из "
            f"{format_duration(state['total_audio_sec'])}.")
        self.ready_page.status.setText(self.stage_description.text())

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
        self.stage_title.setText(title)
        self.stage_description.setText(description)
        self.ready_page.status.setText(description)
        if stage == "recognizing":
            self.inference_state = None
            self.inference_eta = InferenceEta()
        self.progress.setRange(0, 0)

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
        self.elapsed_label.setText(f"Прошло: {format_duration(elapsed)}")
        if (self.download_event is not None and
                time.monotonic() - self.last_message_at >= 10 and
                not self.waiting_notice_shown):
            self.stage_description.setText(
                self.stage_description.text() + "\nОжидаем данные сервера.")
            self.waiting_notice_shown = True

    def _show_result(self):
        elapsed = time.monotonic() - self.started_at if self.started_at else 0
        if self.no_speech:
            self.result_title.setText("Речь не найдена")
            self.result_summary.setText(
                "Результаты сохранены, но в записи не обнаружены речевые фрагменты.")
            self.open_md_btn.setEnabled(False)
        else:
            duration = (f"Запись: {format_duration(self.source_duration_sec)}. "
                        if self.source_duration_sec is not None else "")
            self.result_title.setText("Расшифровка готова")
            self.result_summary.setText(
                f"{duration}Обработка заняла {format_duration(elapsed)}. "
                "Текстовая версия сохранена в Markdown.")
            self.open_md_btn.setEnabled(self.md_path is not None)
        self.open_json_btn.setEnabled(self.json_path is not None)
        self.open_dir_btn.setEnabled(self.json_path is not None)
        self.pages.setCurrentWidget(self.result_page)

    def _show_error(self, message, code=None):
        self.last_error = message
        self.result_title.setText("Не удалось завершить распознавание")
        self.result_summary.setText(message)
        self.retry_cpu_btn.hide()
        self.retry_download_btn.hide()
        if code == GPU_OUT_OF_MEMORY:
            self.retry_cpu_btn.show()
        if code == MODEL_DOWNLOAD_FAILED:
            self.retry_download_btn.show()
        self.open_md_btn.setEnabled(False)
        self.open_json_btn.setEnabled(False)
        self.open_dir_btn.setEnabled(False)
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
        self.progress.setRange(0, 100)
        self.progress.setFormat("%p%")
        self.progress.setValue(0)
        if cancelled:
            self.pages.setCurrentWidget(self.ready_page)
            self.ready_page.status.setText(
                "Обработка отменена. Частичный результат не сохраняется.")
            self.stage_description.setText(self.ready_page.status.text())
            return
        if code != 0 or not self.completed:
            message = self.error_message or ERROR_MESSAGES[PROCESS_FAILED]
            self._show_error(message, self.error_code or PROCESS_FAILED)
            self.details_toggle.setChecked(True)
            return
        self.progress.setValue(100)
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
        self.cancel_btn.setEnabled(running)

    def _prepare_another_run(self):
        self._reset_run_state()
        self.pages.setCurrentWidget(self.ready_page)
        self.ready_page.status.setText("Выберите запись или перетащите её в окно.")
        self.progress.setValue(0)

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
