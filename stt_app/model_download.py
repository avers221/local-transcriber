"""Download only the pinned inference files and report real transfer bytes.

huggingface-hub 0.36 has no byte callback in hf_hub_download, so the progress
bar it creates is replaced while downloading. The adapter covers both HTTP and
Xet, but it leans on internals: check it when the hub version changes.
"""

from .huggingface_progress import download_progress
from .errors import AppError, MODEL_DOWNLOAD_FAILED


MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36"
# The seven files the model needs at inference time.
MODEL_FILES = (
    "config.json", "modeling_gigaam.py", "e2e_tokenizer.model",
    "raw_tokenizer.model", "vad_config.json", "vad.safetensors",
    "model.safetensors",
)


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
            except PermissionError:
                raise
            except Exception as exc:
                raise AppError(
                    MODEL_DOWNLOAD_FAILED,
                    filename=name,
                ) from exc
            report.emit("log", f"Файл модели скачан: {name}")
    report.emit("log", "Скачивание файлов модели завершено.")
