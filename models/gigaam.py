"""GigaAM backend: the pinned spec the CLI downloads and runs by default.

Only the data lives here; loading and progress stay in ``stt.py`` because the
CLI owns ``prepare_model`` and the model's own long-form pipeline.
"""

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


def is_available() -> bool:
    """GigaAM fetches its assets on the first run, so it is always usable."""
    return True
