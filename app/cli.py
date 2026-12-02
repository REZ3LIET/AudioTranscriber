"""Command-line transcription (no server needed).

    python -m app.cli meeting.m4a -f srt -o meeting.srt --speakers 3
"""
from __future__ import annotations

import argparse
import sys

from .config import settings  # noqa: F401  (privacy env vars first)
from .audio import decode
from .engine import Engine, Options
from .formats import FORMATS, render


def main() -> None:
    ap = argparse.ArgumentParser(description="Local audio transcription with speaker labels.")
    ap.add_argument("file")
    ap.add_argument("-f", "--format", choices=list(FORMATS), default="txt")
    ap.add_argument("-o", "--output", help="output path (default: stdout)")
    ap.add_argument("-l", "--language", help="e.g. en, hi (default: auto-detect)")
    ap.add_argument("--translate", action="store_true", help="translate to English")
    ap.add_argument("--no-diarize", action="store_true")
    ap.add_argument("--speakers", type=int, help="exact number of speakers")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--prompt", help="vocabulary hints")
    a = ap.parse_args()

    engine = Engine()
    opts = Options(language=a.language, task="translate" if a.translate else "transcribe",
                   diarize=not a.no_diarize, num_speakers=a.speakers, min_speakers=a.min_speakers,
                   max_speakers=a.max_speakers, initial_prompt=a.prompt)
    audio = decode(a.file)

    def progress(stage: str, frac: float) -> None:
        print(f"\r{stage:<13} {frac * 100:5.1f}%", end="", file=sys.stderr, flush=True)

    result = engine.run(audio, opts, progress)
    print(file=sys.stderr)
    if result["meta"].get("diarization_note"):
        print("warning:", result["meta"]["diarization_note"], file=sys.stderr)
    text = render(a.format, result["utterances"], result["meta"])
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
