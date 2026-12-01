#!/usr/bin/env python3
"""
gui.py — PyQt6 front-end for stt.py.

A thin client: recognition runs in a separate child process
(`python stt.py <file> --language <lang>`); the GUI only launches it,
reads its stdout, estimates approximate progress, and opens the results.

Run:
  python gui.py

Flow:
  1. file picker; 2. language; 3. "Распознать" -> progress bar
  (approximate, estimated from device speed) and process log;
  4. "Отмена" kills the child process; 5. on completion — buttons to
  open the JSON / Markdown / result folder.

NOTE: stdout strings of stt.py are part of the contract
(RESULT_LINE / DEVICE_LINE below); the UI itself is in Russian on purpose.
"""

import re
import subprocess
import sys
from pathlib import Path

from reporting import LineBuffer

from PyQt6.QtCore import QProcess, QProcessEnvironment, QUrl, QTimer
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

STT_SCRIPT = Path(__file__).resolve().parent / "stt.py"

# Rough recognition speed per device, "X times faster than realtime".
# Progress is therefore approximate and marked with "≈".
SPEED_BY_DEVICE = {"cuda": 10.0, "cpu": 4.0}

RESULT_LINE = re.compile(r"^Результат: (.+) и (.+)$", re.MULTILINE)
DEVICE_LINE = re.compile(r"^Устройство: (\w+)$", re.MULTILINE)

FILE_FILTER = (
    "Аудио и видео (*.mp4 *.mkv *.mov *.webm *.avi *.wav *.mp3 *.flac "
    "*.m4a *.ogg *.aac *.opus *.wma);;Все файлы (*)"
)


def probe_duration(path: Path) -> float:
    """Recording duration in seconds (ffprobe), for progress estimation."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True,
                         check=True, timeout=30).stdout
    return float(out.strip().splitlines()[0])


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
        self.recognize_started = False   # saw the "Распознавание" stdout line
        self.elapsed_sec = 0.0
        self.expected_sec: float | None = None
        self.device = "cpu"
        self.json_path: Path | None = None
        self.md_path: Path | None = None
        self.duration = 0.0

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
        self.progress.setFormat("≈ %p%")
        self.progress.setToolTip(
            "Прогресс приблизительный: оценивается по длительности записи "
            "и примерной скорости устройства. На первом запуске модель "
            "скачивается (~1,6 ГБ) — это дополнительное время до начала "
            "расчёта прогресса.")
        self.status = QLabel("Выберите файл и нажмите «Распознать».")

        # --- process log ------------------------------------------------------
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(120)
        self.log.setPlaceholderText(
            "Здесь появится вывод процесса распознавания…")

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
        try:
            self.duration = probe_duration(src)
        except Exception:
            QMessageBox.critical(
                self, "Не удалось прочитать аудио",
                "ffprobe не смог прочитать файл. Проверьте, что он "
                "содержит аудиодорожку и что ffmpeg/ffprobe установлены.")
            return

        self._set_running(True)
        self.log.clear()
        self.output_lines = []
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()
        self.cancelled = False
        self.recognize_started = False
        self.elapsed_sec = 0.0
        self.expected_sec = None
        self.json_path = self.md_path = None
        self.progress.setValue(0)
        self.status.setText(
            f"Запуск… Длительность записи: {self.duration / 60:.0f} мин.")

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")        # uniform stdout encoding
        env.insert("PYTHONIOENCODING", "utf-8")

        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(env)
        self.proc.setProgram(sys.executable)
        self.proc.setArguments([
            "-u", str(STT_SCRIPT), str(src),
            "--language", self.lang_combo.currentData(),
        ])
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(self._on_stderr)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self.proc.start()

    def cancel(self) -> None:
        if self.proc is not None:
            self.cancelled = True
            self.proc.kill()
        self._set_running(False)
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
            self.output_lines.append(line)
            self.log.appendPlainText(line)

            m = DEVICE_LINE.match(line)
            if m:
                self.device = m.group(1)

            if line.startswith("Распознавание"):
                # this is where the actual clock starts
                self.recognize_started = True
                speed = SPEED_BY_DEVICE.get(self.device, 4.0)
                self.expected_sec = (self.duration / speed) * 1.05 + 1
                self.status.setText(
                    "Распознавание… Прогресс приблизительный (≈). "
                    "Первый запуск дополнительно скачивает модель (~1,6 ГБ).")
                self.timer.start()

    def _on_stderr(self) -> None:
        if self.proc is None:
            return
        self._consume_stderr(bytes(self.proc.readAllStandardError()))

    def _consume_stderr(self, data: bytes, final: bool = False) -> None:
        for line in self.stderr_buffer.feed(data, final):
            if line.strip():
                self.log.appendPlainText(line)

    def _tick(self) -> None:
        if not self.recognize_started or self.expected_sec is None:
            return
        self.elapsed_sec += 1
        pct = min(99, int(100 * self.elapsed_sec / self.expected_sec))
        self.progress.setValue(pct)
        remain = max(0, self.expected_sec - self.elapsed_sec)
        mm, ss = divmod(int(remain), 60)
        self.status.setText(
            f"Распознавание… ≈{pct}% (осталось порядка {mm}:{ss:02d})")

    # ------------------------------------------------------------- finishing --

    def _on_finished(self) -> None:
        self._on_stdout()
        self._on_stderr()
        self._consume_stdout(b"", final=True)
        self._consume_stderr(b"", final=True)
        self.timer.stop()
        code = self.proc.exitCode() if self.proc else 1
        self.proc = None
        self._set_running(False)

        if self.cancelled:
            # user-cancelled run: exit code is nonzero by definition,
            # this is not an error — messages were already set in cancel()
            self.progress.setValue(0)
            return

        if code != 0:
            self.progress.setValue(0)
            tail = "\n".join(self.output_lines[-5:])
            self.status.setText("Ошибка. Подробности — в логе ниже.")
            QMessageBox.critical(self, "Распознавание не завершено",
                                 "Процесс завершился с ошибкой.\n\n"
                                 f"{tail}")
            return

        self.progress.setValue(100)
        text = "\n".join(self.output_lines)
        m = RESULT_LINE.search(text)
        if m:
            self.json_path = Path(m.group(1).strip())
            self.md_path = Path(m.group(2).strip())
        self.open_json_btn.setEnabled(self.json_path is not None)
        self.open_md_btn.setEnabled(self.md_path is not None)
        self.open_dir_btn.setEnabled(self.json_path is not None)

        segs = ""
        for line in self.output_lines:
            if line.startswith("Сегментов:"):
                segs = line
        self.status.setText(f"Готово. {segs}.")
        self.log.appendPlainText("— завершено успешно —")

    def _on_proc_error(self, err) -> None:
        if err == QProcess.ProcessError.Crashed:
            return  # already handled in cancel()/_on_finished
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
