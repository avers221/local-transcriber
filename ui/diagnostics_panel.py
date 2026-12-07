"""Expandable user and technical diagnostics for the GUI."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication, QPlainTextEdit, QPushButton, QToolButton, QVBoxLayout, QWidget,
)
from core.messages import GUI_MESSAGES


class DiagnosticsPanel(QWidget):
    """Keep bounded logs, expose diagnostics controls, and copy without repeats."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.user_lines: list[str] = []
        self.diagnostic_lines: list[str] = []
        self.warning_explanations: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.details_toggle = QToolButton()
        self.details_toggle.setText(GUI_MESSAGES["details"])
        self.details_toggle.setCheckable(True)
        self.details_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.details_toggle.toggled.connect(self._toggle_details)

        self.details_panel = QWidget()
        panel_layout = QVBoxLayout(self.details_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setPlaceholderText(GUI_MESSAGES["user_log_placeholder"])
        self.technical_log = QPlainTextEdit()
        self.technical_log.setReadOnly(True)
        self.technical_log.setMaximumBlockCount(500)
        self.technical_log.setPlaceholderText(GUI_MESSAGES["technical_log_placeholder"])
        self.copy_diagnostics_btn = QPushButton(GUI_MESSAGES["copy_diagnostics"])
        self.copy_diagnostics_btn.clicked.connect(self.copy_diagnostics)
        panel_layout.addWidget(self.log)
        panel_layout.addWidget(self.technical_log)
        panel_layout.addWidget(
            self.copy_diagnostics_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self.details_panel.hide()
        layout.addWidget(self.details_toggle)
        layout.addWidget(self.details_panel)

    def append_user(self, message: str) -> None:
        self.user_lines.append(message)
        self.user_lines = self.user_lines[-100:]
        self._append_diagnostic(message)
        self.log.appendPlainText(message)

    def append_technical(self, message: str) -> None:
        self.technical_log.appendPlainText(message)
        self._append_diagnostic(message)
        self.details_toggle.setText(GUI_MESSAGES["details_with_diagnostics"])

    def _append_diagnostic(self, message: str) -> None:
        self.diagnostic_lines.append(message)
        self.diagnostic_lines = self.diagnostic_lines[-100:]

    def add_warning_explanation(self, message: str) -> bool:
        if message in self.warning_explanations:
            return False
        self.warning_explanations.add(message)
        return True

    def copy_diagnostics(self) -> None:
        text = "\n".join(self.diagnostic_lines)
        QApplication.clipboard().setText(text)
        self.append_user(GUI_MESSAGES["diagnostics_copied"])

    def clear(self) -> None:
        self.user_lines.clear()
        self.diagnostic_lines.clear()
        self.warning_explanations.clear()
        self.log.clear()
        self.technical_log.clear()
        self.details_toggle.setText(GUI_MESSAGES["details"])
        self.details_toggle.setChecked(False)

    def _toggle_details(self, expanded: bool) -> None:
        self.details_panel.setVisible(expanded)
        self.details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
