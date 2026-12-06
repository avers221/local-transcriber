#!/usr/bin/env python3
"""PyQt6 Widgets front-end for the local transcription CLI."""

import sys
import time
from pathlib import Path

from PyQt6.QtCore import QUrl, QTimer, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from stt_app.reporting import (InferenceEta, explain_download_warning,
                               format_download, format_duration)
from stt_app.transcription_runner import TranscriptionRunner

STT_SCRIPT = Path(__file__).resolve().parent / "stt.py"
FILE_FILTER = (
    "Аудио и видео (*.mp4 *.mkv *.mov *.webm *.avi *.wav *.mp3 *.flac "
    "*.m4a *.ogg *.aac *.opus *.wma);;Все файлы (*)"
)
LANGUAGES = (
    ("ru", "Русский"), ("en", "Английский"), ("kk", "Казахский"),
    ("ky", "Киргизский"), ("uz", "Узбекский"), ("be", "Белорусский"),
    ("fr", "Французский"), ("es", "Испанский"), ("ba", "Башкирский"),
    ("ka", "Грузинский"), ("hy", "Армянский"), ("ro", "Румынский"),
    ("tk", "Туркменский"), ("az", "Азербайджанский"), ("tg", "Таджикский"),
    ("de", "Немецкий"), ("it", "Итальянский"), ("nl", "Нидерландский"),
    ("pl", "Польский"), ("pt", "Португальский"), ("tt", "Татарский"),
    ("auto", "Определить автоматически"),
)


class DropArea(QFrame):
    """A simple accessible drop target; validation is owned by its parent."""

    def __init__(self, on_drop, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("dropArea")
        self.on_drop = on_drop
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)
        self.title = QLabel("Перетащите аудио- или видеофайл сюда")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        layout.addWidget(self.title)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile()
                                              for url in event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        local_files = [url.toLocalFile() for url in event.mimeData().urls()
                       if url.isLocalFile()]
        if local_files and self.on_drop(local_files[0]):
            event.acceptProposedAction()
        else:
            event.ignore()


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
        self._build_ready_page()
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

    def _build_ready_page(self):
        self.ready_page = QWidget()
        layout = QVBoxLayout(self.ready_page)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(16)

        self.drop_area = DropArea(self.set_selected_file)
        self.drop_area.setMinimumHeight(130)
        layout.addWidget(self.drop_area)

        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("Путь к аудио- или видеофайлу…")
        self.file_edit.textChanged.connect(self._on_path_edited)
        self.file_edit.returnPressed.connect(self._select_typed_file)
        self.browse_btn = QPushButton("Выбрать файл…")
        self.browse_btn.clicked.connect(self.pick_file)
        self.selected_file_label = QLabel()
        self.selected_file_label.setWordWrap(True)
        self.selected_file_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choose_another_btn = QPushButton("Выбрать другой файл…")
        self.choose_another_btn.clicked.connect(self.pick_file)
        self.choose_another_btn.hide()
        file_row = QHBoxLayout()
        file_row.addWidget(self.selected_file_label, stretch=1)
        file_row.addWidget(self.browse_btn)
        file_row.addWidget(self.choose_another_btn)
        layout.addLayout(file_row)

        settings = QGridLayout()
        settings.setHorizontalSpacing(12)
        settings.setVerticalSpacing(10)
        self.language_combo = QComboBox()
        for code, label in LANGUAGES:
            self.language_combo.addItem(label, code)
        self.language_combo.setToolTip(
            "Если язык записи известен, выберите его явно для лучшего результата.")
        self.device_combo = QComboBox()
        for code, label in (("auto", "Автоматически"), ("cpu", "Процессор"),
                            ("cuda", "Видеокарта NVIDIA")):
            self.device_combo.addItem(label, code)
        settings.addWidget(QLabel("Язык записи:"), 0, 0)
        settings.addWidget(self.language_combo, 0, 1)
        settings.addWidget(QLabel("Устройство:"), 0, 2)
        settings.addWidget(self.device_combo, 0, 3)
        layout.addLayout(settings)

        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("Дополнительные настройки")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        layout.addWidget(self.advanced_toggle)

        self.advanced_panel = QWidget()
        advanced = QGridLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.words_checkbox = QCheckBox("Пословные временные метки")
        self.group_sec_spin = QSpinBox()
        self.group_sec_spin.setRange(1, 3600)
        self.group_sec_spin.setValue(120)
        self.raw_checkbox = QCheckBox("Сохранять необработанный текст")
        self.raw_checkbox.setChecked(True)
        self.group_sec_spin.setToolTip("Длительность абзаца в Markdown, секунд")
        advanced.addWidget(self.words_checkbox, 0, 0, 1, 2)
        advanced.addWidget(QLabel("Абзац в Markdown, секунд:"), 1, 0)
        advanced.addWidget(self.group_sec_spin, 1, 1)
        advanced.addWidget(self.raw_checkbox, 2, 0, 1, 2)
        self.advanced_panel.hide()
        layout.addWidget(self.advanced_panel)

        self.status = QLabel("Выберите запись или перетащите её в окно.")
        self.status.setWordWrap(True)
        self.start_btn = QPushButton("Распознать")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.start)
        layout.addWidget(self.status)
        layout.addStretch(1)
        layout.addWidget(self.start_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self.pages.addWidget(self.ready_page)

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

    def _toggle_advanced(self, expanded):
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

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

    def set_selected_file(self, raw: str) -> bool:
        path = Path(raw).expanduser()
        if not path.is_file():
            self.status.setText(f"Файл не найден: {raw}")
            return False
        if path.suffix.lower() in (".json", ".md"):
            self.status.setText("Выберите аудио- или видеофайл, не JSON/Markdown.")
            return False
        self.file_edit.setText(str(path))
        self.selected_file_label.setText(f"♫  {path.name}\n{path.parent}")
        self.drop_area.show()
        self.drop_area.title.setText("Перетащите другой аудио- или видеофайл сюда")
        self.drop_area.setMinimumHeight(64)
        self.browse_btn.hide()
        self.choose_another_btn.show()
        self.status.setText("Файл выбран. Проверьте язык и нажмите «Распознать».")
        return True

    def _on_path_edited(self, value):
        if not value.strip():
            self.selected_file_label.clear()
            self.drop_area.title.setText("Перетащите аудио- или видеофайл сюда")
            self.drop_area.setMinimumHeight(130)
            self.drop_area.show()
            self.browse_btn.show()
            self.choose_another_btn.hide()

    def _select_typed_file(self):
        self.set_selected_file(self.file_edit.text().strip())

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать файл", "", FILE_FILTER)
        if path:
            self.set_selected_file(path)

    def start(self) -> None:
        raw = self.file_edit.text().strip()
        if not raw or not self.set_selected_file(raw):
            QMessageBox.warning(self, "Неверный файл",
                                self.status.text() or "Выберите аудио- или видеофайл.")
            return

        self._reset_run_state()
        source = Path(raw).expanduser()
        self.processing_file_label.setText(source.name)
        self.stage_title.setText("Подготовка записи")
        self.stage_description.setText("Проверяем файл и готовим модель.")
        self.progress.setRange(0, 0)
        self.pages.setCurrentWidget(self.processing_page)
        self._set_running(True)
        self.started_at = self.last_message_at = time.monotonic()
        self.stage_message = "Подготовка записи"
        self.timer.start()
        self.runner.start(
            STT_SCRIPT, source, self.language_combo.currentData(),
            device=self.device_combo.currentData(),
            words=self.words_checkbox.isChecked(),
            group_sec=self.group_sec_spin.value(),
            no_raw=not self.raw_checkbox.isChecked(),
        )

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
            self.no_speech = "речь в записи не найдена" in event["message"].lower()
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
        self.status.setText(text)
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
        self.status.setText(self.stage_description.text())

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
        self.status.setText(description)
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

    def _show_error(self, message):
        self.last_error = message
        self.result_title.setText("Не удалось завершить распознавание")
        self.result_summary.setText(message)
        self.retry_cpu_btn.hide()
        self.retry_download_btn.hide()
        if "памяти видеокарты" in message:
            self.retry_cpu_btn.show()
        if "загрузить модель" in message:
            self.retry_download_btn.show()
        self.open_md_btn.setEnabled(False)
        self.open_json_btn.setEnabled(False)
        self.open_dir_btn.setEnabled(False)
        self.details_toggle.setChecked(True)
        self.pages.setCurrentWidget(self.result_page)

    def _retry_on_cpu(self):
        self.device_combo.setCurrentIndex(self.device_combo.findData("cpu"))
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
            self.status.setText("Обработка отменена. Частичный результат не сохраняется.")
            self.stage_description.setText(self.status.text())
            return
        if code != 0 or not self.completed:
            self._show_error(self._friendly_error())
            self.details_toggle.setChecked(True)
            return
        self.progress.setValue(100)
        self._show_result()

    def _friendly_error(self):
        diagnostics = "\n".join(self.output_lines).lower()
        if "out of memory" in diagnostics or "cuda out of memory" in diagnostics:
            return ("Не хватило памяти видеокарты. Закройте приложения, "
                    "использующие GPU, или выберите процессор и повторите запуск.")
        if "не удалось скачать файл модели" in diagnostics or "connection" in diagnostics:
            return "Не удалось загрузить модель. Проверьте подключение к интернету и повторите загрузку."
        if "permission denied" in diagnostics or "access is denied" in diagnostics:
            return "Нет доступа для сохранения результата. Проверьте права на папку рядом с записью."
        if "ffmpeg" in diagnostics or "ffprobe" in diagnostics:
            return "Для чтения аудио нужны ffmpeg и ffprobe в PATH. Установите их и перезапустите приложение."
        if "no audio stream" in diagnostics or "содержит аудиодорожку" in diagnostics:
            return "В выбранном файле не удалось найти или прочитать аудиодорожку."
        return "Процесс завершился с ошибкой. Откройте «Подробности» для диагностики."

    def _on_proc_error(self) -> None:
        self._set_running(False)
        self._show_error("Не удалось запустить процесс распознавания. Проверьте установку приложения.")
        self.details_toggle.setChecked(True)

    def _on_runtime_process_error(self, error: str) -> None:
        self._on_stderr_line(f"Ошибка процесса QProcess: {error}")

    def _set_running(self, running: bool) -> None:
        for widget in (self.file_edit, self.browse_btn, self.choose_another_btn,
                       self.drop_area,
                       self.language_combo,
                       self.device_combo, self.advanced_toggle, self.start_btn,
                       self.words_checkbox, self.group_sec_spin,
                       self.raw_checkbox):
            widget.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def _prepare_another_run(self):
        self._reset_run_state()
        self.pages.setCurrentWidget(self.ready_page)
        self.status.setText("Выберите запись или перетащите её в окно.")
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
