"""Own the child transcription process and decode its output protocol."""

import json
import sys

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from .reporting import LineBuffer


class TranscriptionRunner(QObject):
    event_received = pyqtSignal(dict)
    invalid_event = pyqtSignal(str)
    stderr_line = pyqtSignal(str)
    finished = pyqtSignal(int, bool)
    failed_to_start = pyqtSignal()
    process_error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process: QProcess | None = None
        self.cancelled = False
        self.process_error_received = False
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()

    def start(self, script, source, language):
        if self.process is not None:
            raise RuntimeError("A transcription process is already running")
        self.cancelled = False
        self.process_error_received = False
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")

        process = QProcess(self)
        self.process = process
        process.setProcessEnvironment(env)
        process.setProgram(sys.executable)
        process.setArguments([
            "-u", str(script), str(source), "--language", language, "--events",
        ])
        process.readyReadStandardOutput.connect(self._on_stdout)
        process.readyReadStandardError.connect(self._on_stderr)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        process.start()

    def cancel(self):
        if self.process is not None:
            self.cancelled = True
            self.process.kill()

    def stop(self):
        """Terminate and reap the child when the owning window is closing."""
        process = self.process
        if process is None:
            return
        self.cancelled = True
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(3000)

    def consume_stdout(self, data: bytes, final: bool = False):
        for line in self.stdout_buffer.feed(data, final):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("v") != 1:
                    raise ValueError("Unsupported event")
                self.event_received.emit(event)
            except (ValueError, TypeError, KeyError):
                self.invalid_event.emit(line)

    def consume_stderr(self, data: bytes, final: bool = False):
        for line in self.stderr_buffer.feed(data, final):
            if line.strip():
                self.stderr_line.emit(line)

    def _on_stdout(self):
        if self.process is not None:
            self.consume_stdout(bytes(self.process.readAllStandardOutput()))

    def _on_stderr(self):
        if self.process is not None:
            self.consume_stderr(bytes(self.process.readAllStandardError()))

    def _on_finished(self, code, _status):
        self._on_stdout()
        self._on_stderr()
        self.consume_stdout(b"", final=True)
        self.consume_stderr(b"", final=True)
        cancelled = self.cancelled
        process, self.process = self.process, None
        if process is not None:
            process.deleteLater()
        self.finished.emit(code, cancelled)

    def _on_error(self, error):
        if error == QProcess.ProcessError.Crashed:
            return  # the finished signal handles crashes and user cancellation
        if error == QProcess.ProcessError.FailedToStart:
            process, self.process = self.process, None
            if process is not None:
                process.deleteLater()
            self.failed_to_start.emit()
            return

        if not self.process_error_received:
            self.process_error_received = True
            self.process_error.emit(error.name)
        if self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
