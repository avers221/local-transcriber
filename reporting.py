"""Small, dependency-free helpers shared by the CLI and its clients."""

import codecs
import json
import math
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


class InferenceEta:
    """Estimate remaining time from recent observed speech-audio throughput."""

    def __init__(self, warmup_intervals: int = 1, window: int = 8):
        self.warmup_intervals = warmup_intervals
        self.window = window
        self.samples: list[tuple[int, float]] = []
        self.last_processed = 0
        self.last_processed_audio_sec = 0.0
        self.last_update = None
        self.total = None
        self.total_audio_sec = None
        self.started_at = None

    def update(self, event: dict, now: float) -> dict | None:
        total = int(event["total_segments"])
        processed = min(total, int(event["processed_segments"]))
        total_audio = float(event.get("total_audio_sec", total))
        processed_audio = min(total_audio, float(
            event.get("processed_audio_sec", processed)))
        self.total = total
        self.total_audio_sec = total_audio
        elapsed_total = float(event.get("inference_elapsed_sec", 0))
        if processed <= self.last_processed:
            return None
        if self.last_update is not None:
            audio_delta = processed_audio - self.last_processed_audio_sec
            elapsed = now - self.last_update
            if elapsed > 0 and audio_delta > 0:
                self.samples.append((audio_delta, elapsed))
                self.samples = self.samples[-self.window:]
        self.last_processed = processed
        self.last_processed_audio_sec = processed_audio
        self.last_update = now
        if self.started_at is None:
            self.started_at = now - elapsed_total

        remaining = max(0, total - processed)
        remaining_audio = max(0.0, total_audio - processed_audio)
        if processed >= total:
            return {"processed": processed, "total": total,
                    "processed_audio_sec": processed_audio,
                    "total_audio_sec": total_audio,
                    "eta_sec": 0, "ready": True, "remaining": 0,
                    "remaining_audio_sec": 0.0}
        # Don't extrapolate from only the first large/slow batch.
        if self.samples:
            seconds_per_audio_second = (sum(seconds for _, seconds in self.samples) /
                                        sum(audio for audio, _ in self.samples))
        elif elapsed_total > 0 and processed_audio > 0:
            seconds_per_audio_second = elapsed_total / processed_audio
        else:
            return {"processed": processed, "total": total, "eta_sec": None,
                    "ready": False, "remaining": remaining,
                    "processed_audio_sec": processed_audio,
                    "total_audio_sec": total_audio,
                    "remaining_audio_sec": remaining_audio}
        if len(self.samples) < self.warmup_intervals and not elapsed_total:
            return {"processed": processed, "total": total, "eta_sec": None,
                    "ready": False, "remaining": remaining}
        eta = seconds_per_audio_second * remaining_audio
        if not math.isfinite(eta):
            return {"processed": processed, "total": total, "eta_sec": None,
                    "ready": False, "remaining": remaining,
                    "processed_audio_sec": processed_audio,
                    "total_audio_sec": total_audio,
                    "remaining_audio_sec": remaining_audio}
        return {"processed": processed, "total": total, "eta_sec": eta,
                "ready": True, "remaining": remaining,
                "processed_audio_sec": processed_audio,
                "total_audio_sec": total_audio,
                "remaining_audio_sec": remaining_audio}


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
