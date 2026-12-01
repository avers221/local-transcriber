"""Small, dependency-free helpers shared by the CLI and its clients."""

import codecs
import json
import sys
import threading


def explain_download_warning(line: str) -> str | None:
    """Explain known nonfatal Hub warnings without hiding the original."""
    if "cache-system uses symlinks" in line:
        return ("Предупреждение, не ошибка: Windows не разрешает символические "
                "ссылки. Скачивание продолжится, но кэш может занимать больше места. "
                "При желании включите режим разработчика Windows; запуск "
                "от администратора не требуется.")
    if "Xet Storage is enabled" in line and "not installed" in line:
        return ("Предупреждение, не ошибка: hf-xet отсутствует, скачивание "
                "продолжится по HTTP. Для установки hf-xet повторите install.bat "
                "(Windows) или ./install.sh (Linux/macOS).")
    return None


def format_duration(seconds: float) -> str:
    """Format a user-facing duration; machine values remain in seconds."""
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} ч {minutes} мин {seconds} с"
    if minutes:
        return f"{minutes} мин {seconds} с"
    return f"{seconds} с"


def format_download(event: dict) -> str:
    """Render actual per-file transfer counters, never a guessed total."""
    size = max(0, event["downloaded_bytes"])
    total = event.get("total_bytes")
    rate = event.get("bytes_per_sec", 0)
    text = f"Скачивание модели: {event['file']} · {size / 1_000_000:.1f} МБ"
    if total:
        text += f" из {total / 1_000_000:.1f} МБ"
    if rate > 0:
        text += f" · {rate / 1_000_000:.1f} МБ/с"
        if total and total > size:
            text += f" · Осталось примерно {format_duration((total - size) / rate)}"
    return text


class Reporter:
    """Write either human-readable messages or versioned JSON Lines."""

    def __init__(self, events=False, stream=None):
        self.events = events
        self.stream = stream if stream is not None else sys.stdout
        self.lock = threading.Lock()

    def emit(self, event, message, **fields):
        if event == "download_progress":
            message = format_download(fields)
        text = (json.dumps({"v": 1, "event": event, "message": message, **fields},
                           ensure_ascii=False) if self.events else message)
        with self.lock:
            print(text, file=self.stream, flush=True)


class LineBuffer:
    """Decode a pipe incrementally, retaining incomplete UTF-8 and lines."""

    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""

    def feed(self, data: bytes, final: bool = False) -> list[str]:
        self.pending += self.decoder.decode(data, final=final)
        lines = self.pending.split("\n")
        self.pending = lines.pop()
        if final and self.pending:
            lines.append(self.pending)
            self.pending = ""
        return [line.rstrip("\r") for line in lines]
