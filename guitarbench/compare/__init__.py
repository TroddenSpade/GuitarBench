"""Multi-recording audio comparison and analysis for GuitarBench.

The package is intentionally independent from the live-bench capture stack.  It
loads existing recordings, preserves the original bytes, and analyses explicit
analysis copies (original-level and loudness-matched).  Nothing here changes the
original files or the instant capture path.
"""

from .models import ANALYSIS_VERSION, PreprocessSettings, RecordingMeta
from .loader import SUPPORTED_EXTENSIONS, AudioLoadError, load_audio, store_original
from .preprocessing import PreparedAudio, prepare_audio, loudness_lufs
from .features import extract_features
from .comparison import compare_recordings, compare_all_pairs

__all__ = [
    "ANALYSIS_VERSION",
    "PreprocessSettings",
    "RecordingMeta",
    "SUPPORTED_EXTENSIONS",
    "AudioLoadError",
    "load_audio",
    "store_original",
    "PreparedAudio",
    "prepare_audio",
    "loudness_lufs",
    "extract_features",
    "compare_recordings",
    "compare_all_pairs",
]
