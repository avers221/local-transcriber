"""Download only the pinned inference files and report real transfer bytes.

huggingface-hub 0.36 has no byte callback in hf_hub_download, so the progress
bar it creates is replaced while downloading. The adapter covers both HTTP and
Xet, but it leans on internals: check it when the hub version changes.
"""

from .gigaam import MODEL_FILES, MODEL_ID, MODEL_REVISION
from .huggingface_progress import download_progress
from core.errors import AppError, MODEL_DOWNLOAD_FAILED
from core.messages import DOWNLOAD_MESSAGES


def prepare_model(report, *, cache_dir=None, files=MODEL_FILES,
                  repo_id=MODEL_ID, revision=MODEL_REVISION):
    """Check the exact revision offline, downloading missing assets only."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"repo_id": repo_id, "revision": revision,
               "cache_dir": cache_dir}
    report.emit("stage", DOWNLOAD_MESSAGES["cache_check"],
                stage="model_cache")
    missing = []
    for name in files:
        try:
            hf_hub_download(filename=name, local_files_only=True, **options)
        except LocalEntryNotFoundError:
            missing.append(name)
    if not missing:
        return

    report.emit("stage", DOWNLOAD_MESSAGES["downloading"],
                stage="model_downloading")
    with download_progress(report):
        for index, name in enumerate(missing, 1):
            report.emit("stage", DOWNLOAD_MESSAGES["file_progress"].format(
                        name=name, index=index, count=len(missing)),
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
            report.emit("log", DOWNLOAD_MESSAGES["file_downloaded"].format(name=name))
    report.emit("log", DOWNLOAD_MESSAGES["downloaded"])
