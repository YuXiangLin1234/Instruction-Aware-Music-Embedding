"""Decode full recordings and cache frozen audio features."""

import subprocess
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

RATE = 24000


def read_audio(path):
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != RATE and audio.size:
            ratio = gcd(rate, RATE)
            audio = resample_poly(audio, RATE // ratio, rate // ratio)
        if audio.size and np.isfinite(audio).all():
            return audio
    except (RuntimeError, ValueError):
        pass
    result = subprocess.run(
        [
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
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        timeout=90,
        check=False,
    )
    audio = np.frombuffer(result.stdout, dtype="<f4")
    if result.returncode or not len(audio) or not np.isfinite(audio).all():
        return None
    return audio


def decode(item):
    key, path = item
    audio = read_audio(path)
    if audio is None:
        raise ValueError(f"Could not decode benchmark track {key}")
    return resample_poly(audio, 2, 3).astype(np.float32, copy=False)


def audio_windows(audio, window):
    windows = [audio[start : start + window] for start in range(0, len(audio), window)]
    # Pad only for the audio frontend. Pool using the real window durations.
    return [np.pad(w, (0, max(0, 640 - len(w)))) for w in windows], [
        len(w) for w in windows
    ]


class WindowCache:
    def __init__(self, encoder, paths, workers, *, cache_gib=2):
        self.encoder = encoder
        self.cache_bytes = cache_gib * 1024**3
        self.paths = paths
        self.workers = workers
        self.cache = OrderedDict()
        self.bytes = 0

    def load(self, i):
        waveform = decode((i, self.paths[i]))
        return audio_windows(waveform, self.encoder.window_samples)

    @torch.no_grad()
    def featurize(self, windows, durations):
        features = [
            self.encoder.audio_features([window])[0].cpu() for window in windows
        ]
        return features, durations, sum(row.nbytes for row in features)

    def prepare(self, tracks):
        absent = [int(i) for i in tracks if i not in self.cache]
        return {
            i: self.featurize(*loaded)
            for i, loaded in zip(absent, self.workers.map(self.load, absent))
        }

    def store(self, prepared):
        for i, entry in prepared.items():
            if i not in self.cache:
                self.cache[i] = entry
                self.bytes += entry[2]

    def populate(self, tracks):
        self.store(self.prepare(tracks))

    def prefetched(self, batches):
        """Yield batches with their audio ready, preparing the next batch while the GPU works on this one."""
        with ThreadPoolExecutor(max_workers=1) as background:
            pending = None
            for batch, upcoming in zip(batches, [*batches[1:], None]):
                self.store(pending.result() if pending else self.prepare(batch.tracks))
                pending = upcoming and background.submit(self.prepare, upcoming.tracks)
                yield batch
