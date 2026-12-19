"""Audio decoding and byte-preserving storage.

Supported formats: WAV, FLAC, MP3, AIFF and OGG.  WAV is decoded without any
third-party dependency through the standard library.  The other containers are
decoded through SoundFile/libsndfile when it is installed; if it is unavailable
the loader raises an actionable error instead of silently failing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import shutil
import uuid
import wave

import numpy as np

SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3", ".aiff", ".aif", ".ogg")


class AudioLoadError(RuntimeError):
    pass


@dataclass
class LoadedAudio:
    samples: np.ndarray  # float64, shape (frames, channels), values nominal -1..1
    sample_rate: int
    metadata: dict


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_wav_stdlib(path: Path) -> LoadedAudio:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
        comp = handle.getcomptype()
    if comp != "NONE":
        raise AudioLoadError(f"Unsupported compressed WAV encoding: {comp}")
    if width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        data = (data - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        signed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise AudioLoadError(f"Unsupported WAV sample width: {width} bytes")
    data = data.reshape(-1, channels)
    return LoadedAudio(
        samples=np.ascontiguousarray(data, dtype=np.float64),
        sample_rate=int(rate),
        metadata={
            "format": "WAV",
            "subtype": f"PCM_{width * 8}",
            "channels": channels,
            "sample_rate": int(rate),
            "frames": int(frames),
            "duration_s": frames / rate if rate else 0.0,
            "decoder": "stdlib-wave",
        },
    )


def _decode_with_soundfile(path: Path) -> LoadedAudio:
    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise AudioLoadError(
            f"Reading {path.suffix.upper()} requires the optional 'soundfile' package. "
            "Install it with: pip install soundfile"
        ) from exc
    try:
        info = sf.info(str(path))
        data, rate = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(f"Could not decode {path.name}: {exc}") from exc
    return LoadedAudio(
        samples=np.ascontiguousarray(data, dtype=np.float64),
        sample_rate=int(rate),
        metadata={
            "format": str(info.format).upper(),
            "subtype": str(info.subtype),
            "channels": int(info.channels),
            "sample_rate": int(info.samplerate),
            "frames": int(info.frames),
            "duration_s": float(info.duration),
            "decoder": "soundfile",
        },
    )


def load_audio(path: str | os.PathLike[str]) -> LoadedAudio:
    """Decode a supported file into float64 samples without modifying it."""
    p = Path(path)
    if not p.exists():
        raise AudioLoadError(f"File not found: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(
            f"Unsupported audio format '{p.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if p.suffix.lower() == ".wav":
        try:
            return _decode_wav_stdlib(p)
        except Exception:
            # Float WAV and unusual WAV variants go through SoundFile.
            try:
                return _decode_with_soundfile(p)
            except AudioLoadError:
                raise
            except Exception as exc:
                raise AudioLoadError(f"Could not decode WAV file {p.name}: {exc}") from exc
    return _decode_with_soundfile(p)


def store_original(source: str | os.PathLike[str], store_dir: str | os.PathLike[str]) -> tuple[Path, str, int]:
    """Copy a recording byte-for-byte into managed storage.

    The source is never modified.  The original filename and extension are
    retained in a unique folder so the managed copy remains easy to identify.
    """
    src = Path(source)
    if not src.exists():
        raise AudioLoadError(f"File not found: {src}")
    if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(f"Unsupported audio format: {src.suffix}")
    digest = file_sha256(src)
    target_dir = Path(store_dir) / "originals" / f"{digest[:12]}-{uuid.uuid4().hex[:6]}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / src.name
    shutil.copy2(src, target)
    if file_sha256(target) != digest:
        raise AudioLoadError(f"Byte-preserving copy failed for {src.name}")
    return target, digest, target.stat().st_size
