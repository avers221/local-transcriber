"""Generic model registry: which backends exist and which are usable offline.

The CLI and the GUI never name a concrete model themselves; they ask this
registry. A backend is a module exposing pinned spec data (``NAME``,
``MODEL_ID``, ...) and ``is_available()``, which must answer from the local
cache without touching the network.
"""

from . import gigaam, whisper

# Registered backends in default order; the first one is the default model.
BACKENDS = (gigaam, whisper)

DEFAULT_MODEL = gigaam.NAME


def known_models() -> tuple:
    """Every registered backend, usable or not (the --model choices)."""
    return tuple(BACKENDS)


def get_model(name: str):
    """Return the registered backend for ``name``, or None."""
    return next((backend for backend in BACKENDS if backend.NAME == name), None)


def available_models() -> tuple:
    """Backends whose assets are present locally, in registration order."""
    return tuple(backend for backend in BACKENDS if backend.is_available())
