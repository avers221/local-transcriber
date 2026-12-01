#!/usr/bin/env python3
"""
gui.py — PyQt6 front-end for stt.py.

A thin client: recognition runs in a separate child process
(`python stt.py <file> --language <lang>`); the GUI only launches it,
reads its events, shows download progress and elapsed time, and opens results.

Run:
  python gui.py

Flow:
  1. file picker; 2. language; 3. "Распознать" -> progress bar
   (byte-based for downloads, indeterminate for inference) and process log;
  4. "Отмена" kills the child process; 5. on completion — buttons to
  open the JSON / Markdown / result folder.

The child uses versioned JSON Lines events; stderr contains diagnostics.
The UI itself is in Russian on purpose.
"""

import json
import sys
import time
from pathlib import Path

from reporting import (InferenceEta, LineBuffer, explain_download_warning,
                       format_download, format_duration)

from PyQt6.QtCore import QProcess, QProcessEnvironment, QUrl, QTimer
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

STT_SCRIPT = Path(__file__).resolve().parent / "stt.py"

FILE_FILTER = (
    "Аудио и видео (*.mp4 *.mkv *.mov *.webm *.avi *.wav *.mp3 *.flac "
    "*.m4a *.ogg *.aac *.opus *.wma);;Все файлы (*)"
)


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Speech-to-Text — GigaAM-Multilingual-v2")
        self.setMinimumWidth(640)
        self.resize(800, 560)

        self.proc: QProcess | None = None
        self.cancelled = False
        self.output_lines: list[str] = []
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()
        self.warning_explanations: set[str] = set()
        self.recognize_started = False
        self.device = "cpu"
        self.json_path: Path | None = None
        self.md_path: Path | None = None
        self.started_at = 0.0
        self.last_message_at = 0.0
        self.stage_message = ""
        self.completed = False
        self.inference_eta = InferenceEta()
        self.inference_state: dict | None = None
        self.download_event: dict | None = None
        self.last_download_log_at = 0.0
        self.last_download_file = ""

        # --- file picker row ------------------------------------------------
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("Путь к аудио- или видеофайлу…")
        self.browse_btn = QPushButton("Обзор…")
        self.browse_btn.clicked.connect(self.pick_file)

        file_row = QHBoxLayout()
        file_row.addWidget(self.file_edit, stretch=1)
        file_row.addWidget(self.browse_btn)

        # --- language and start/stop buttons --------------------------------
        self.lang_combo = QComboBox()
        for code, label in (("ru", "Русский"), ("en", "Английский"),
                            ("auto", "Определить автоматически")):
            self.lang_combo.addItem(label, code)
        self.start_btn = QPushButton("Распознать")
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.setEnabled(False)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Язык записи:"))
        ctrl_row.addWidget(self.lang_combo)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.start_btn)
        ctrl_row.addWidget(self.cancel_btn)

        # --- progress bar and status line ----------------------------------
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.progress.setToolTip(
            "При скачивании — реальные байты текущего файла. "
            "При распознавании модель не сообщает прогресс: "
            "показываются движущийся индикатор и прошедшее время, без оценки остатка.")
        self.status = QLabel("Выберите файл и нажмите «Распознать».")
        self.status.setWordWrap(True)

        # --- process log ------------------------------------------------------
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(120)
        self.log.setPlaceholderText(
            "Здесь появится вывод процесса распознавания…")
        self.details_toggle = QCheckBox("Технические подробности")
        self.technical_log = QPlainTextEdit()
        self.technical_log.setReadOnly(True)
        self.technical_log.setMaximumHeight(180)
        self.technical_log.hide()
        self.details_toggle.toggled.connect(self.technical_log.setVisible)

        # --- result buttons ---------------------------------------------------
        self.open_json_btn = QPushButton("Открыть JSON")
        self.open_md_btn = QPushButton("Открыть Markdown")
        self.open_dir_btn = QPushButton("Показать в папке")
        for btn in (self.open_json_btn, self.open_md_btn, self.open_dir_btn):
            btn.setEnabled(False)
        self.open_json_btn.clicked.connect(lambda: self._open(self.json_path))
        self.open_md_btn.clicked.connect(lambda: self._open(self.md_path))
        self.open_dir_btn.clicked.connect(self._show_in_folder)

        result_row = QHBoxLayout()
        result_row.addStretch(1)
        result_row.addWidget(self.open_json_btn)
        result_row.addWidget(self.open_md_btn)
        result_row.addWidget(self.open_dir_btn)

        # --- layout ------------------------------------------------------------
        root = QVBoxLayout(self)
        root.addLayout(file_row)
        root.addLayout(ctrl_row)
        root.addWidget(self.progress)
        root.addWidget(self.status)
        root.addWidget(self.log, stretch=1)
        root.addWidget(self.details_toggle)
        root.addWidget(self.technical_log)
        root.addLayout(result_row)

        # progress ticker
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)

    # ---------------------------------------------------------------- picking --

    def pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать файл",
                                              "", FILE_FILTER)
        if path:
            self.file_edit.setText(path)
            self.status.setText(f"Выбран: {Path(path).name}. "
                                "Нажмите «Распознать».")

    # ----------------------------------------------------------------- start --

    def start(self) -> None:
        raw = self.file_edit.text().strip()
        if not raw:
            QMessageBox.warning(self, "Нет файла",
                                "Сначала выберите аудио- или видеофайл.")
            return
        src = Path(raw)
        if not src.is_file():
            QMessageBox.warning(self, "Файл не найден",
                                f"Файла «{raw}» не существует.")
            return
        if src.suffix.lower() in (".json", ".md"):
            QMessageBox.warning(self,
                                "Неверный тип файла",
                                "На вход нужен аудио- или видеофайл, "
                                "а не JSON/Markdown.")
            return
        self._set_running(True)
        self.log.clear()
        self.technical_log.clear()
        self.details_toggle.setText("Технические подробности")
        self.output_lines = []
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()
        self.warning_explanations.clear()
        self.cancelled = False
        self.recognize_started = False
        self.json_path = self.md_path = None
        self.completed = False
        self.inference_eta = InferenceEta()
        self.inference_state = None
        self.download_event = None
        self.last_download_log_at = 0.0
        self.last_download_file = ""
        self.device = "cpu"
        self.started_at = self.last_message_at = time.monotonic()
        self.stage_message = "Запуск процесса…"
        self.progress.setRange(0, 0)
        self.status.setText(self.stage_message)
        self._append_log(
            "Подготовка модели. При первом запуске потребуется скачать около "
            "1,6 ГБ с Hugging Face. Нужен интернет; аудиофайл никуда не отправляется.")
        self.timer.start()

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")        # uniform stdout encoding
        env.insert("PYTHONIOENCODING", "utf-8")

        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(env)
        self.proc.setProgram(sys.executable)
        self.proc.setArguments([
            "-u", str(STT_SCRIPT), str(src),
            "--language", self.lang_combo.currentData(),
            "--events",
        ])
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self.proc.start()

    def cancel(self) -> None:
        self.timer.stop()
        if self.proc is not None:
            self.cancelled = True
            self.proc.kill()
        self.cancel_btn.setEnabled(False)
        self.status.setText("Отменено. Частичный результат не сохраняется "
                            "(см. README, раздел об ограничениях).")

    # --------------------------------------------------------------- output --

    def _on_stdout(self) -> None:
        if self.proc is None:
            return
        self._consume_stdout(bytes(self.proc.readAllStandardOutput()))

    def _consume_stdout(self, data: bytes, final: bool = False) -> None:
        for line in self.stdout_buffer.feed(data, final):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("v") != 1:
                    raise ValueError("Unsupported event")
                self._on_event(event)
            except (ValueError, TypeError, KeyError):
                self._append_log(f"Некорректное событие процесса: {line}")

    def _append_log(self, message: str) -> None:
        self.last_message_at = time.monotonic()
        self.output_lines.append(message)
        self.output_lines = self.output_lines[-100:]
        self.log.appendPlainText(message)

    def _on_event(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "download_progress":
            self.download_event = event
            self.last_message_at = time.monotonic()
            text = format_download(event)
            self.status.setText(text)
            total = event.get("total_bytes")
            if total:
                self.progress.setRange(0, 100)
                self.progress.setFormat("Скачивание: %p%")
                self.progress.setValue(min(100, int(100 * event["downloaded_bytes"] / total)))
            else:
                self.progress.setRange(0, 0)
            if (event["file"] != self.last_download_file or
                    time.monotonic() - self.last_download_log_at >= 5):
                self._append_log(text)
                self.last_download_file = event["file"]
                self.last_download_log_at = time.monotonic()
            return
        if kind == "inference_total":
            self.inference_state = {
                "processed": 0,
                "total": int(event["total_segments"]),
                "processed_audio_sec": 0.0,
                "total_audio_sec": float(event.get("total_audio_sec", 0)),
                "eta_sec": None,
                "ready": False,
                "remaining": int(event["total_segments"]),
            }
            self.progress.setRange(0, 100)
            self.progress.setFormat("Распознавание: %p%")
            self.progress.setValue(0)
            self.stage_message = (f"VAD завершён: речевых фрагментов — "
                                  f"{self.inference_state['total']}. "
                                  "Начинаем распознавание.")
            self.status.setText(self.stage_message)
            self._append_log(self.stage_message)
            return
        if kind == "inference_progress":
            self.last_message_at = time.monotonic()
            self.inference_state = self.inference_eta.update(event, time.monotonic())
            if self.inference_state:
                state = self.inference_state
                self.progress.setRange(0, 100)
                pct = (int(100 * state["processed_audio_sec"] /
                           state["total_audio_sec"])
                       if state["total_audio_sec"] > 0 else 0)
                self.progress.setValue(min(99, pct))
                self.progress.setFormat("Распознавание: %p%")
                if state["remaining"] == 0:
                    estimate = "Распознавание завершено; сохранение результатов"
                elif state["ready"]:
                    estimate = f"Осталось примерно {format_duration(state['eta_sec'])}"
                else:
                    estimate = ("Остаток уточняется по первым пакетам"
                                if state["total"] > state["processed"]
                                else "Распознавание завершается")
                if state["ready"] and state["remaining"] > 0:
                    estimate += " (оценка уточняется)"
                self.stage_message = (
                    f"Распознавание… обработано {state['processed']} из {state['total']} "
                    f"фрагментов ({format_duration(state['processed_audio_sec'])} "
                    f"речи из {format_duration(state['total_audio_sec'])}). {estimate}.")
                self.status.setText(self.stage_message)
            return
        if kind not in ("source", "inference_progress"):
            self._append_log(event.get("message", ""))
        if kind == "device":
            self.device = event["device"]
        elif kind == "stage":
            self.download_event = None
            self.stage_message = event["message"]
            self.recognize_started = event["stage"] == "recognizing"
            if self.recognize_started:
                self.inference_state = None
                self.inference_eta = InferenceEta()
                self.progress.setRange(0, 0)
                self.stage_message = "Анализ записи и поиск речи (VAD)… Остаток уточнится после анализа."
            else:
                self.progress.setRange(0, 0)
            self.status.setText(self.stage_message)
        elif kind == "completed":
            self.json_path = Path(event["json_path"])
            self.md_path = Path(event["md_path"])
            self.completed = True

    def _on_stderr(self) -> None:
        if self.proc is None:
            return
        self._consume_stderr(bytes(self.proc.readAllStandardError()))

    def _consume_stderr(self, data: bytes, final: bool = False) -> None:
        for line in self.stderr_buffer.feed(data, final):
            if line.strip():
                self.technical_log.appendPlainText(line)
                self.details_toggle.setText("Технические подробности (есть сообщения)")
                self.output_lines.append(line)
                self.output_lines = self.output_lines[-100:]
                self.last_message_at = time.monotonic()
                explanation = explain_download_warning(line)
                if explanation and explanation not in self.warning_explanations:
                    self.warning_explanations.add(explanation)
                    self._append_log(explanation)

    def _tick(self) -> None:
        elapsed = time.monotonic() - self.started_at
        if self.download_event is not None:
            text = format_download(self.download_event)
            if time.monotonic() - self.last_message_at >= 10:
                text += " · Ожидание новых данных от сервера…"
            self.status.setText(text)
            return
        self.status.setText(f"{self.stage_message} Общее время: {format_duration(elapsed)}")
        if time.monotonic() - self.last_message_at > 60:
            self.status.setText(self.status.text() +
                                " · Новых сообщений от процесса нет; можно отменить.")

    # ------------------------------------------------------------- finishing --

    def _on_finished(self) -> None:
        self._on_stdout()
        self._on_stderr()
        self._consume_stdout(b"", final=True)
        self._consume_stderr(b"", final=True)
        self.timer.stop()
        code = self.proc.exitCode() if self.proc else 1
        if self.proc:
            self.proc.deleteLater()
        self.proc = None
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setFormat("%p%")

        if self.cancelled:
            # user-cancelled run: exit code is nonzero by definition,
            # this is not an error — messages were already set in cancel()
            self.progress.setValue(0)
            return

        if code != 0 or not self.completed:
            self.progress.setValue(0)
            tail = "\n".join(self.output_lines[-12:])
            self.status.setText("Ошибка. Подробности — в логе ниже.")
            QMessageBox.critical(self, "Распознавание не завершено",
                                 "Процесс завершился с ошибкой.\n\n"
                                 f"{tail}")
            return

        self.progress.setValue(100)
        self.open_json_btn.setEnabled(self.json_path is not None)
        self.open_md_btn.setEnabled(self.md_path is not None)
        self.open_dir_btn.setEnabled(self.json_path is not None)

        elapsed = time.monotonic() - self.started_at
        self.status.setText(f"Готово. Общее время выполнения: {format_duration(elapsed)}.")
        self.log.appendPlainText("— завершено успешно —")

    def _on_proc_error(self, err) -> None:
        if err == QProcess.ProcessError.Crashed:
            return  # already handled in cancel()/_on_finished
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        if self.proc:
            self.proc.deleteLater()
            self.proc = None
        self.status.setText("Не удалось запустить процесс распознавания.")
        QMessageBox.critical(self, "Ошибка запуска",
                             "Не удалось запустить stt.py.\n"
                             "Проверьте установку (README, раздел 2).")

    # ---------------------------------------------------------------- common --

    def _set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.file_edit.setEnabled(not running)
        self.browse_btn.setEnabled(not running)
        self.lang_combo.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        if running:
            for button in (self.open_json_btn, self.open_md_btn, self.open_dir_btn):
                button.setEnabled(False)
        if not running:
            self.timer.stop()

    def _open(self, path: Path | None) -> None:
        if path and path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _show_in_folder(self) -> None:
        if self.json_path is None:
            return
        folder = self.json_path.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
