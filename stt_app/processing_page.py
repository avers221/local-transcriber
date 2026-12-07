"""Progress presentation for an active transcription run."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from .reporting import format_duration


class ProcessingPage(QWidget):
    """Render stage, download, inference, elapsed-time, and cancel state."""

    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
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
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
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

    def show_stage(self, title: str, description: str) -> None:
        self.stage_title.setText(title)
        self.stage_description.setText(description)
        self.progress.setRange(0, 0)

    def set_source_name(self, name: str) -> None:
        self.processing_file_label.setText(name)

    def show_download(self, description: str, downloaded_bytes: int,
                      total_bytes: int | None) -> None:
        self.stage_title.setText("Скачивание модели")
        self.stage_description.setText(description)
        if total_bytes:
            self.progress.setRange(0, 100)
            self.progress.setFormat("Скачивание текущего файла: %p%")
            self.progress.setValue(min(100, int(100 * downloaded_bytes / total_bytes)))
        else:
            self.progress.setRange(0, 0)

    def show_inference_total(self, description: str) -> None:
        self.progress.setRange(0, 100)
        self.progress.setFormat("Распознавание: %p%")
        self.progress.setValue(0)
        self.stage_title.setText("Распознавание речи")
        self.stage_description.setText(description)

    def show_inference(self, state: dict) -> str:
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
        description = (
            f"{estimate}\nОбработано речи: "
            f"{format_duration(state['processed_audio_sec'])} из "
            f"{format_duration(state['total_audio_sec'])}.")
        self.stage_description.setText(description)
        return description

    def set_elapsed(self, seconds: float) -> None:
        self.elapsed_label.setText(f"Прошло: {format_duration(seconds)}")

    def show_waiting_notice(self) -> None:
        self.stage_description.setText(
            self.stage_description.text() + "\nОжидаем данные сервера.")

    def finish_progress(self, success: bool = False) -> None:
        self.progress.setRange(0, 100)
        self.progress.setFormat("%p%")
        self.progress.setValue(100 if success else 0)

    def set_running(self, running: bool) -> None:
        self.cancel_btn.setEnabled(running)
