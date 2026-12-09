"""Own the child transcription process and decode its output protocol."""

import json
import math
import sys

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from core.reporting import LineBuffer
# The registry is metadata only (names, pinned specs, availability) and pulls
# in no inference libraries, so the event runner may ask it for the default.
from models.registry import DEFAULT_MODEL

_KNOWN_EVENTS = {
    "stage", "source", "device", "download_progress", "log", "warning",
    "error", "inference_total", "inference_progress", "completed", "models",
}

_EVENT_FIELDS = {
    "stage": {"stage": str, "message": str},
    "source": {"duration_sec": (int, float), "message": str},
    "device": {"device": str, "message": str},
    "models": {"models": list, "message": str},
    "download_progress": {
        "file": str, "downloaded_bytes": int,
        "total_bytes": (int, type(None)), "bytes_per_sec": (int, float),
        "message": str,
    },
    "log": {"message": str},
    "warning": {"message": str},
    "error": {"message": str},
    "inference_total": {
        "total_segments": int, "total_audio_sec": (int, float), "message": str,
    },
    "inference_progress": {
        "processed_segments": int, "total_segments": int,
        "processed_audio_sec": (int, float), "total_audio_sec": (int, float),
        "message": str,
    },
    "completed": {
        "json_path": str, "md_path": str, "elapsed_sec": (int, float),
        "message": str,
    },
}


def _valid_event(event: dict) -> bool:
    """Validate known v1 event payloads; unknown names remain forward-compatible."""
    kind = event.get("event")
    if kind not in _EVENT_FIELDS:
        return False
    for name, expected in _EVENT_FIELDS[kind].items():
        value = event.get(name)
        if not isinstance(value, expected) or isinstance(value, bool):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
    if kind in ("error", "warning") and "code" in event:
        if not isinstance(event["code"], str) or not event["code"]:
            return False
    if kind == "models" and not _valid_models(event["models"]):
        return False
    return True


def _valid_models(models) -> bool:
    """Each entry needs a name and a list of [code, label] language pairs."""
    for entry in models:
        if not isinstance(entry, dict):
            return False
        if not isinstance(entry.get("name"), str) or not entry["name"]:
            return False
        languages = entry.get("languages")
        if not isinstance(languages, list):
            return False
        for pair in languages:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                    not all(isinstance(item, str) and item for item in pair)):
                return False
    return True


class TranscriptionRunner(QObject):
    event_received = pyqtSignal(dict)
    invalid_event = pyqtSignal(str)
    stderr_line = pyqtSignal(str)
    finished = pyqtSignal(int, bool, bool)
    failed_to_start = pyqtSignal()
    process_error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process: QProcess | None = None
        self.cancelled = False
        self.process_error_received = False
        self.stdout_buffer = LineBuffer()
        self.stderr_buffer = LineBuffer()

    def start(self, script, source, language, *, model=None, device="auto",
              words=False, group_sec=120, no_raw=False):
        if self.process is not None:
            raise RuntimeError("A transcription process is already running")
        arguments = ["-u", str(script), str(source), "--model",
                     model or DEFAULT_MODEL, "--language", language,
                     "--device", device, "--group-sec", str(group_sec)]
        if words:
            arguments.append("--words")
        if no_raw:
            arguments.append("--no-raw")
        arguments.append("--events")
        self._spawn(script, arguments)

    def start_list_models(self, script):
        """Run ``--list-models`` in its own short-lived child process."""
        if self.process is not None:
            raise RuntimeError("A process is already running")
        self._spawn(script, ["-u", str(script), "--list-models", "--events"])

    def _spawn(self, script, arguments):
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
        process.setArguments(arguments)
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
                kind = event.get("event")
                if not isinstance(kind, str) or not kind:
                    raise ValueError("Missing event kind")
                if kind in _KNOWN_EVENTS and not _valid_event(event):
                    raise ValueError("Invalid event payload")
                if kind not in _KNOWN_EVENTS:
                    continue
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

    def _on_finished(self, code, status):
        self._on_stdout()
        self._on_stderr()
        self.consume_stdout(b"", final=True)
        self.consume_stderr(b"", final=True)
        cancelled = self.cancelled
        process, self.process = self.process, None
        if process is not None:
            process.deleteLater()
        crashed = status == QProcess.ExitStatus.CrashExit
        self.finished.emit(code, cancelled, crashed)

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
