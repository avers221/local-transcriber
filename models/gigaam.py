"""GigaAM backend: the pinned spec the CLI downloads and runs by default.

Only the data lives here. Loading and progress stay in ``stt.py`` because the
CLI owns ``prepare_model`` and the model's own long-form pipeline, so the
callables below simply hand the work back to it — which also keeps the
``patch("stt.*")`` seams the test suite relies on.
"""

from core.messages import GUI_MESSAGES, LANGUAGE_KEYS

NAME = "gigaam"
MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36"
# The seven files the model needs at inference time.
MODEL_FILES = (
    "config.json", "modeling_gigaam.py", "e2e_tokenizer.model",
    "raw_tokenizer.model", "vad_config.json", "vad.safetensors",
    "model.safetensors",
)
# Recorded in the JSON so a later reader knows how segments were produced.
SEGMENTATION = "vad (built into the model's transcribe_longform)"
# Languages this backend accepts, as (code, label) pairs for the CLI event.
LANGUAGES = tuple((code, GUI_MESSAGES[key]) for code, key in LANGUAGE_KEYS)


def is_available() -> bool:
    """GigaAM fetches its assets on the first run, so it is always usable."""
    return True


def resolve_device(device: str) -> str:
    """Resolve ``auto`` against the CUDA torch reports."""
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def is_out_of_memory(exc: BaseException) -> bool:
    import torch
    return isinstance(exc, torch.cuda.OutOfMemoryError)


# ~1.5 GB of weights plus the whole decoded waveform in RAM
# (float32, 16 kHz mono: 64 KB per second of audio).
MEMORY_BASE_BYTES = int(1.5 * 1024 ** 3)
MEMORY_BYTES_PER_SEC = 64 * 1024


def required_memory_bytes(duration_sec: float) -> int:
    """Peak RAM the long-form pipeline needs for a recording this long."""
    return MEMORY_BASE_BYTES + int(MEMORY_BYTES_PER_SEC * duration_sec)


def load(report, *, device: str, fp16: bool):
    """Prepare the assets, then build the model offline through the CLI."""
    from transformers import AutoModel
    import stt
    return stt.load_model(AutoModel, report, trust_remote_code=True,
                          device=device, fp16_encoder=fp16)


def transcribe_with_progress(model, path, language, words, report):
    """The long-form pipeline belongs to the CLI; delegate to it unchanged."""
    import stt
    return stt.transcribe_with_progress(model, path, language, words, report)
