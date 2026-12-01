"""Byte-progress adapter for the pinned huggingface-hub download interface."""

from contextlib import contextmanager
import importlib
import io
import time


@contextmanager
def download_progress(report):
    """Bridge Hub tqdm byte updates to events and restore its hook on exit."""
    from tqdm import tqdm as BaseProgress

    try:
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        original = progress_module.tqdm
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Установленная версия huggingface-hub несовместима с адаптером "
            "прогресса загрузки. Проверьте requirements.txt."
        ) from exc

    class Progress(BaseProgress):
        def __init__(self, *args, **kwargs):
            self._ready = False
            kwargs.pop("name", None)
            kwargs["disable"] = False
            kwargs["file"] = io.StringIO()
            super().__init__(*args, **kwargs)
            # A pipe or HF_HUB_DISABLE_PROGRESS_BARS must not disable events.
            self._started = time.monotonic()
            self._initial = self.n
            self._last_report = 0.0
            self._ready = True
            self._emit(force=True)

        def display(self, *args, **kwargs):
            # The GUI/CLI renders events, not terminal escape sequences.
            pass

        def _emit(self, force=False):
            if not self._ready:
                return
            now = time.monotonic()
            if not force and now - self._last_report < 0.5:
                return
            self._last_report = now
            size = max(0, int(self.n))
            total = int(self.total) if self.total is not None else None
            rate = max(0, size - self._initial) / max(0.001, now - self._started)
            report.emit("download_progress", "Скачивание модели…",
                        file=self.desc, downloaded_bytes=size, total_bytes=total,
                        bytes_per_sec=rate)

        def update(self, n=1):
            result = super().update(n)
            self._emit()
            return result

        def close(self):
            if getattr(self, "_ready", False):
                self._emit(force=True)
                self._ready = False
            super().close()

    progress_module.tqdm = Progress
    try:
        yield
    finally:
        progress_module.tqdm = original
