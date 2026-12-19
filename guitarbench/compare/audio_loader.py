"""Compatibility module name for audio loading.

The implementation lives in :mod:`guitarbench.compare.loader`; this module keeps
the requested ``audio_loader.py`` import path available for callers and tests.
"""

from .loader import (
    SUPPORTED_EXTENSIONS,
    AudioLoadError,
    LoadedAudio,
    file_sha256,
    load_audio,
    store_original,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "AudioLoadError",
    "LoadedAudio",
    "file_sha256",
    "load_audio",
    "store_original",
]
