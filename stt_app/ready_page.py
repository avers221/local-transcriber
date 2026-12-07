"""File selection and transcription options for the GUI ready state."""

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)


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
    """Drop target that accepts a local file and delegates validation."""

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
        if event.mimeData().hasUrls() and any(
                url.isLocalFile() for url in event.mimeData().urls()):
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


class ReadyPage(QWidget):
    """Select a source and options, then emit a request to begin processing."""

    start_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_source: Path | None = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(16)

        self.drop_target = DropArea(self.set_selected_file)
        self.drop_target.setMinimumHeight(130)
        layout.addWidget(self.drop_target)

        self.selected_file_label = QLabel()
        self.selected_file_label.setWordWrap(True)
        self.selected_file_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.browse_btn = QPushButton("Выбрать файл…")
        self.browse_btn.clicked.connect(self.pick_file)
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
        self.advanced_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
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
        self.start_btn.clicked.connect(self.start_requested.emit)
        layout.addWidget(self.status)
        layout.addStretch(1)
        layout.addWidget(self.start_btn, alignment=Qt.AlignmentFlag.AlignRight)

    @property
    def options(self) -> dict:
        """Return selected CLI options without exposing widget details."""
        return {
            "language": self.language_combo.currentData(),
            "device": self.device_combo.currentData(),
            "words": self.words_checkbox.isChecked(),
            "group_sec": self.group_sec_spin.value(),
            "no_raw": not self.raw_checkbox.isChecked(),
        }

    def set_selected_file(self, raw: str) -> bool:
        path = Path(raw).expanduser()
        if not path.is_file():
            self.status.setText(f"Файл не найден: {raw}")
            return False
        if path.suffix.lower() in (".json", ".md"):
            self.status.setText("Выберите аудио- или видеофайл, не JSON/Markdown.")
            return False
        self.selected_source = path
        self.selected_file_label.setText(f"♫  {path.name}\n{path.parent}")
        self.drop_target.show()
        self.drop_target.title.setText(
            "Перетащите другой аудио- или видеофайл сюда")
        self.drop_target.setMinimumHeight(64)
        self.browse_btn.hide()
        self.choose_another_btn.show()
        self.status.setText("Файл выбран. Проверьте язык и нажмите «Распознать».")
        return True

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать файл", "", FILE_FILTER)
        if path:
            self.set_selected_file(path)

    def set_running(self, running: bool) -> None:
        for widget in (self.browse_btn, self.choose_another_btn,
                       self.drop_target, self.language_combo, self.device_combo,
                       self.advanced_toggle, self.start_btn, self.words_checkbox,
                       self.group_sec_spin, self.raw_checkbox):
            widget.setEnabled(not running)

    def set_status(self, message: str) -> None:
        self.status.setText(message)

    def select_device(self, device: str) -> None:
        index = self.device_combo.findData(device)
        if index >= 0:
            self.device_combo.setCurrentIndex(index)

    def _toggle_advanced(self, expanded):
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
