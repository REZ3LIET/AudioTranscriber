"""Decode any ffmpeg-readable audio/video file to 16 kHz mono float32 in memory."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np

SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    pass


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def decode(path: str) -> np.ndarray:
    """Return mono float32 samples in [-1, 1] at 16 kHz. Raises AudioError."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise AudioError("Could not decode audio: " + (msg[-1] if msg else "unknown ffmpeg error"))
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise AudioError("The file contains no audio stream.")
    return audio
