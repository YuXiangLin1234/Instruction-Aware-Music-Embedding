"""Audio loading: deterministic clip -> mono float32 at the model's sample rate.

Clips are deterministic (center / start) so that cached features are reproducible and
every model sees exactly the same seconds of audio.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ClipSpec:
    seconds: Optional[float] = 30.0  # None = whole track
    position: str = "center"  # "center" | "start"

    def __post_init__(self):
        if self.position not in ("center", "start"):
            raise ValueError(
                f"clip position must be 'center' or 'start', got {self.position!r}"
            )

    @property
    def key(self) -> str:
        return "full" if self.seconds is None else f"{self.position}{self.seconds:g}s"

    def offset(self, total_seconds: float) -> float:
        if (
            self.seconds is None
            or self.position == "start"
            or total_seconds <= self.seconds
        ):
            return 0.0
        return (total_seconds - self.seconds) / 2


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    try:
        import torch
        import torchaudio.functional as AF

        return AF.resample(torch.from_numpy(x), sr_in, sr_out).numpy()
    except ImportError:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _ffmpeg_decode(path: str, sr: int) -> np.ndarray:
    """Whole file -> mono float32 at `sr` (fallback when libsndfile cannot read it)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300, check=False)
    x = np.frombuffer(result.stdout, dtype="<f4")
    if result.returncode or not len(x):
        raise RuntimeError(
            f"ffmpeg could not decode {path}: {result.stderr.decode(errors='replace')[:200]}"
        )
    return x.astype(np.float32)


def load_clip(
    path: str, sr: int, clip: ClipSpec, duration_hint: Optional[float] = None
) -> np.ndarray:
    """Return a 1-D float32 mono waveform at `sr` (`duration_hint` is unused, kept for callers)."""
    try:
        import soundfile as sf

        with sf.SoundFile(path) as f:
            native_sr, total = f.samplerate, f.frames / f.samplerate
            off = clip.offset(total)
            f.seek(int(off * native_sr))
            n = -1 if clip.seconds is None else int(clip.seconds * native_sr)
            x = f.read(n, dtype="float32", always_2d=True).mean(axis=1)
        x = resample(x, native_sr, sr)
    except Exception:  # libsndfile without MP3 support, odd containers, ...
        x = _ffmpeg_decode(path, sr)
        if clip.seconds is not None:
            off = int(clip.offset(len(x) / sr) * sr)
            x = x[off : off + int(clip.seconds * sr)]
    if x.size == 0:
        raise RuntimeError(f"Empty audio read from {path}")
    return x.astype(np.float32)
