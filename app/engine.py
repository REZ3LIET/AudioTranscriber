"""Model loading + the transcription pipeline (Whisper -> optional diarization -> merge)."""
from __future__ import annotations

import ctypes
import glob
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .config import settings  # noqa: F401  (import first: sets privacy env vars)

import numpy as np
import torch  # import before ctranslate2 so both share torch's cuDNN

from .align import Turn, Utterance, Word, assign_speakers, build_utterances, friendly_speaker_names
from .audio import SAMPLE_RATE

log = logging.getLogger("transcriber")


def _preload_cuda12_libs() -> None:
    """CTranslate2 (faster-whisper) is built against CUDA 12; torch may ship CUDA 13.
    Load the pip-installed cuBLAS 12 so CTranslate2 finds it without LD_LIBRARY_PATH."""
    for pattern in ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12"):
        for base in sys.path:
            for lib in glob.glob(os.path.join(base, pattern)):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError as e:  # pragma: no cover
                    log.warning("Could not preload %s: %s", lib, e)


_preload_cuda12_libs()
from faster_whisper import WhisperModel  # noqa: E402


class Cancelled(Exception):
    pass


@dataclass
class Options:
    language: str | None = None  # None = auto-detect
    task: str = "transcribe"  # or "translate" (to English)
    diarize: bool = True
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    initial_prompt: str | None = None  # spelling hints: names, jargon


ProgressFn = Callable[[str, float], None]  # (stage, fraction 0..1)


class Engine:
    def __init__(self) -> None:
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if settings.device == "auto" else settings.device
        )
        self.compute_type = (
            ("int8_float16" if self.device == "cuda" else "int8")
            if settings.compute_type == "auto"
            else settings.compute_type
        )
        self._whisper: WhisperModel | None = None
        self._diarizer = None
        self.diarization_error: str | None = None
        self._lock = threading.Lock()

    # ---------- model loading ----------
    def whisper(self) -> WhisperModel:
        with self._lock:
            if self._whisper is None:
                t = time.time()
                self._whisper = WhisperModel(
                    settings.whisper_model, device=self.device, compute_type=self.compute_type
                )
                log.info("Loaded Whisper %s on %s/%s in %.1fs", settings.whisper_model,
                         self.device, self.compute_type, time.time() - t)
            return self._whisper

    def diarizer(self):
        with self._lock:
            if self._diarizer is None and self.diarization_error is None:
                try:
                    from pyannote.audio import Pipeline

                    p = Pipeline.from_pretrained(settings.diarization_model)
                    if p is None:
                        raise RuntimeError("pipeline not found in local cache")
                    p.to(torch.device(self.device))
                    self._diarizer = p
                    log.info("Loaded diarization pipeline %s", settings.diarization_model)
                except Exception as e:  # noqa: BLE001
                    self.diarization_error = (
                        f"Diarization model unavailable ({type(e).__name__}: {e}). "
                        "Run `python download_models.py` once (see README)."
                    )
                    log.warning(self.diarization_error)
            return self._diarizer

    def warmup(self) -> None:
        self.whisper()
        self.diarizer()

    def status(self) -> dict:
        return {
            "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "compute_type": self.compute_type,
            "whisper_model": settings.whisper_model,
            "whisper_loaded": self._whisper is not None,
            "diarization_model": settings.diarization_model,
            "diarization_loaded": self._diarizer is not None,
            "diarization_error": self.diarization_error,
            "hf_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
        }

    # ---------- pipeline ----------
    def run(
        self,
        audio: np.ndarray,
        opts: Options,
        progress: ProgressFn,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> dict:
        duration = len(audio) / SAMPLE_RATE
        diarizer = self.diarizer() if opts.diarize else None
        asr_share = 0.75 if diarizer else 1.0

        progress("transcribing", 0.0)
        segments, info = self.whisper().transcribe(
            audio,
            language=opts.language or None,
            task=opts.task,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,  # skip silence; reduces hallucinations
            initial_prompt=opts.initial_prompt or None,
        )
        words: list[Word] = []
        for seg in segments:  # generator: decoding happens lazily here
            if cancelled():
                raise Cancelled()
            if seg.words:
                words += [Word(w.start, w.end, w.word, w.probability) for w in seg.words]
            elif seg.text.strip():
                words.append(Word(seg.start, seg.end, " " + seg.text.strip()))
            progress("transcribing", asr_share * min(1.0, seg.end / max(duration, 1e-6)))

        turns: list[Turn] = []
        if diarizer is not None and words:
            if cancelled():
                raise Cancelled()
            progress("diarizing", asr_share)

            def hook(step_name, step_artifact, file=None, total=None, completed=None):
                if cancelled():
                    raise Cancelled()
                if total and completed is not None:
                    progress("diarizing", asr_share + (1 - asr_share) * 0.9 * completed / total)

            waveform = torch.from_numpy(audio).unsqueeze(0)
            out = diarizer(
                {"waveform": waveform, "sample_rate": SAMPLE_RATE},
                num_speakers=opts.num_speakers,
                min_speakers=opts.min_speakers,
                max_speakers=opts.max_speakers,
                hook=hook,
            )
            ann = getattr(out, "exclusive_speaker_diarization", out)  # pyannote 4 vs 3
            turns = [Turn(s.start, s.end, spk) for s, _, spk in ann.itertracks(yield_label=True)]

        speakers = assign_speakers(words, turns) if turns else [None] * len(words)
        utts: list[Utterance] = build_utterances(words, speakers)
        friendly_speaker_names(utts)
        progress("done", 1.0)

        return {
            "meta": {
                "duration": round(duration, 2),
                "language": info.language,
                "language_probability": round(info.language_probability, 3),
                "task": opts.task,
                "whisper_model": settings.whisper_model,
                "diarized": bool(turns),
                "diarization_note": (self.diarization_error if opts.diarize and diarizer is None else None),
                "speakers": sorted({u.speaker for u in utts if u.speaker}, key=lambda s: int(s.split()[-1])),
            },
            "utterances": [u.to_dict() for u in utts],
        }
