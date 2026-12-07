"""Success and failure presentation for completed transcription runs."""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.errors import GPU_OUT_OF_MEMORY, MODEL_DOWNLOAD_FAILED
from core.reporting import format_duration
from core.messages import RESULT_MESSAGES


class ResultPage(QWidget):
    """Present a run outcome and emit requests for follow-up actions."""

    open_markdown_requested = pyqtSignal()
    open_json_requested = pyqtSignal()
    open_folder_requested = pyqtSignal()
    new_run_requested = pyqtSignal()
    retry_cpu_requested = pyqtSignal()
    retry_download_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 24, 0, 0)
        layout.setSpacing(16)
        self.result_title = QLabel(RESULT_MESSAGES["success_title"])
        self.result_title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.result_summary = QLabel()
        self.result_summary.setWordWrap(True)
        self.open_md_btn = QPushButton(RESULT_MESSAGES["open_text"])
        self.open_md_btn.setDefault(True)
        self.open_md_btn.clicked.connect(self.open_markdown_requested.emit)
        self.open_dir_btn = QPushButton(RESULT_MESSAGES["open_folder"])
        self.open_dir_btn.clicked.connect(self.open_folder_requested.emit)
        self.open_json_btn = QPushButton(RESULT_MESSAGES["open_json"])
        self.open_json_btn.clicked.connect(self.open_json_requested.emit)
        self.new_run_btn = QPushButton(RESULT_MESSAGES["new_run"])
        self.new_run_btn.clicked.connect(self.new_run_requested.emit)
        self.retry_cpu_btn = QPushButton(RESULT_MESSAGES["retry_cpu"])
        self.retry_cpu_btn.clicked.connect(self.retry_cpu_requested.emit)
        self.retry_cpu_btn.hide()
        self.retry_download_btn = QPushButton(RESULT_MESSAGES["retry_download"])
        self.retry_download_btn.clicked.connect(self.retry_download_requested.emit)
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

    def show_success(self, duration_sec: float | None, elapsed_sec: float,
                     no_speech: bool) -> None:
        self.retry_cpu_btn.hide()
        self.retry_download_btn.hide()
        if no_speech:
            self.result_title.setText(RESULT_MESSAGES["no_speech_title"])
            self.result_summary.setText(RESULT_MESSAGES["no_speech_summary"])
            self.open_md_btn.setEnabled(False)
        else:
            duration = (RESULT_MESSAGES["duration_summary"].format(
                            duration=format_duration(duration_sec))
                        if duration_sec is not None else "")
            self.result_title.setText(RESULT_MESSAGES["success_title"])
            self.result_summary.setText(
                duration + RESULT_MESSAGES["elapsed_summary"].format(
                    duration=format_duration(elapsed_sec)))

    def set_output_actions_enabled(self, markdown: bool, json_file: bool) -> None:
        self.open_md_btn.setEnabled(markdown)
        self.open_json_btn.setEnabled(json_file)
        self.open_dir_btn.setEnabled(json_file)

    def reset(self) -> None:
        self.retry_cpu_btn.hide()
        self.retry_download_btn.hide()
        self.set_output_actions_enabled(False, False)

    def show_error(self, message: str, code: str | None) -> None:
        self.result_title.setText(RESULT_MESSAGES["error_title"])
        self.result_summary.setText(message)
        self.retry_cpu_btn.setVisible(code == GPU_OUT_OF_MEMORY)
        self.retry_download_btn.setVisible(code == MODEL_DOWNLOAD_FAILED)
        self.set_output_actions_enabled(False, False)
