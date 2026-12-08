"""File selection and transcription options for the GUI ready state."""

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)
from core.errors import ERROR_MESSAGES, INPUT_NOT_FOUND, INVALID_INPUT_TYPE
from core.messages import GUI_MESSAGES, LANGUAGE_KEYS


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
        self.title = QLabel(GUI_MESSAGES["drop_prompt"])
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
        self.browse_btn = QPushButton(GUI_MESSAGES["browse"])
        self.browse_btn.clicked.connect(self.pick_file)
        self.choose_another_btn = QPushButton(GUI_MESSAGES["browse_another"])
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
        # The model row stays hidden while only one model is usable.
        self.model_label = QLabel(GUI_MESSAGES["model_label"])
        self.model_combo = QComboBox()
        self.model_combo.hide()
        self.model_label.hide()
        self._model_languages: dict[str, list[tuple[str, str]]] = {}
        self.model_combo.currentIndexChanged.connect(self._rebuild_languages)
        settings.addWidget(self.model_label, 0, 0)
        settings.addWidget(self.model_combo, 0, 1)
        self.language_combo = QComboBox()
        for code, key in LANGUAGE_KEYS:
            self.language_combo.addItem(GUI_MESSAGES[key], code)
        self.language_combo.setToolTip(GUI_MESSAGES["language_tooltip"])
        self.device_combo = QComboBox()
        for code, key in (("auto", "device_auto"), ("cpu", "device_cpu"),
                          ("cuda", "device_cuda")):
            self.device_combo.addItem(GUI_MESSAGES[key], code)
        settings.addWidget(QLabel(GUI_MESSAGES["language_label"]), 1, 0)
        settings.addWidget(self.language_combo, 1, 1)
        settings.addWidget(QLabel(GUI_MESSAGES["device_label"]), 1, 2)
        settings.addWidget(self.device_combo, 1, 3)
        layout.addLayout(settings)

        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText(GUI_MESSAGES["advanced_settings"])
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        layout.addWidget(self.advanced_toggle)

        self.advanced_panel = QWidget()
        advanced = QGridLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        self.words_checkbox = QCheckBox(GUI_MESSAGES["word_timestamps"])
        self.group_sec_spin = QSpinBox()
        self.group_sec_spin.setRange(1, 3600)
        self.group_sec_spin.setValue(120)
        self.raw_checkbox = QCheckBox(GUI_MESSAGES["raw_text"])
        self.raw_checkbox.setChecked(True)
        self.group_sec_spin.setToolTip(GUI_MESSAGES["paragraph_duration_tooltip"])
        advanced.addWidget(self.words_checkbox, 0, 0, 1, 2)
        advanced.addWidget(QLabel(GUI_MESSAGES["paragraph_duration_label"]), 1, 0)
        advanced.addWidget(self.group_sec_spin, 1, 1)
        advanced.addWidget(self.raw_checkbox, 2, 0, 1, 2)
        self.advanced_panel.hide()
        layout.addWidget(self.advanced_panel)

        self.status = QLabel(GUI_MESSAGES["ready_status"])
        self.status.setWordWrap(True)
        self.start_btn = QPushButton(GUI_MESSAGES["start"])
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

    @property
    def selected_model(self) -> str | None:
        """The model the user picked, or None while discovery is pending."""
        return self.model_combo.currentData()

    def set_models(self, models: list) -> None:
        """Show the selector only when there is a real choice of models.

        ``models`` is the payload of the CLI's ``models`` event: entries of
        ``{"name", "languages"}`` where languages are [code, label] pairs.
        """
        self._model_languages = {
            entry["name"]: [tuple(pair) for pair in entry["languages"]]
            for entry in models
        }
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for entry in models:
            self.model_combo.addItem(entry["name"], entry["name"])
        self.model_combo.blockSignals(False)
        visible = len(models) >= 2
        self.model_combo.setVisible(visible)
        self.model_label.setVisible(visible)
        self._rebuild_languages()

    def _rebuild_languages(self) -> None:
        """Fill the language list from the selected model's own table."""
        languages = self._model_languages.get(self.model_combo.currentData())
        if not languages:
            return
        current = self.language_combo.currentData()
        self.language_combo.clear()
        for code, label in languages:
            self.language_combo.addItem(label, code)
        index = self.language_combo.findData(current)
        if index < 0:
            index = self.language_combo.findData("auto")
        self.language_combo.setCurrentIndex(max(index, 0))

    def set_selected_file(self, raw: str) -> bool:
        path = Path(raw).expanduser()
        if not path.is_file():
            self.status.setText(ERROR_MESSAGES[INPUT_NOT_FOUND].format(path=raw))
            return False
        if path.suffix.lower() in (".json", ".md"):
            self.status.setText(ERROR_MESSAGES[INVALID_INPUT_TYPE])
            return False
        self.selected_source = path
        self.selected_file_label.setText(f"♫  {path.name}\n{path.parent}")
        self.drop_target.show()
        self.drop_target.title.setText(
            GUI_MESSAGES["drop_another_prompt"])
        self.drop_target.setMinimumHeight(64)
        self.browse_btn.hide()
        self.choose_another_btn.show()
        self.status.setText(GUI_MESSAGES["file_selected"])
        return True

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, GUI_MESSAGES["file_dialog_title"], "",
            GUI_MESSAGES["file_filter"])
        if path:
            self.set_selected_file(path)

    def set_running(self, running: bool) -> None:
        for widget in (self.browse_btn, self.choose_another_btn,
                       self.drop_target, self.language_combo, self.device_combo,
                       self.advanced_toggle, self.start_btn, self.words_checkbox,
                       self.group_sec_spin, self.raw_checkbox, self.model_combo):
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
