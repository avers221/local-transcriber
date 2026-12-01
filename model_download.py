"""Download only the pinned inference assets, reporting real transfer bytes.

Hub 0.36 exposes byte callbacks through its download tqdm, not through the
public hf_hub_download signature. Keep this version-bounded adapter here;
it covers both HTTP and Xet without replacing their cache/retry logic.
"""

from contextlib import contextmanager
import io
import importlib
import time


MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36"
# These are the complete inference assets of the verified revision above.
MODEL_FILES = (
    "config.json", "modeling_gigaam.py", "e2e_tokenizer.model",
    "raw_tokenizer.model", "vad_config.json", "vad.safetensors",
    "model.safetensors",
)


@contextmanager
def download_progress(report):
    """Bridge the Hub's byte updates to events; restore the hook on failure."""
    from tqdm import tqdm as BaseProgress

    progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
    original = progress_module.tqdm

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


def prepare_model(report, *, cache_dir=None, files=MODEL_FILES):
    """Check the exact revision offline, downloading missing assets only."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"repo_id": MODEL_ID, "revision": MODEL_REVISION,
               "cache_dir": cache_dir}
    report.emit("stage", "Проверка файлов модели в локальном кэше…",
                stage="model_cache")
    missing = []
    for name in files:
        try:
            hf_hub_download(filename=name, local_files_only=True, **options)
        except LocalEntryNotFoundError:
            missing.append(name)
    if not missing:
        return

    report.emit("stage", "Скачивание недостающих файлов модели с Hugging Face… "
                "Ожидание соединения. Аудиофайл никуда не отправляется.",
                stage="model_downloading")
    with download_progress(report):
        for index, name in enumerate(missing, 1):
            report.emit("stage", f"Скачивание модели: {name} "
                        f"(файл {index} из {len(missing)}). Ожидание данных…",
                        stage="model_downloading")
            try:
                hf_hub_download(filename=name, **options)
            except Exception as exc:
                raise RuntimeError(
                    f"Не удалось скачать файл модели {name}. Проверьте интернет "
                    "и свободное место на диске. Подробности — в технической диагностике."
                ) from exc
            report.emit("log", f"Файл модели скачан: {name}")
    report.emit("log", "Скачивание файлов модели завершено.")
