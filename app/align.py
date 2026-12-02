"""Pure functions: merge Whisper word timestamps with diarization turns.

Kept free of ML imports so it can be unit-tested quickly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str  # Whisper words carry their leading space, e.g. " hello"
    probability: float = 1.0


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


@dataclass
class Utterance:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 3), round(self.end, 3)
        for w in d["words"]:
            w["start"], w["end"] = round(w["start"], 3), round(w["end"], 3)
            w["probability"] = round(w["probability"], 3)
        return d


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers(words: list[Word], turns: list[Turn], max_gap: float = 1.0) -> list[str | None]:
    """Pick a speaker per word: largest time overlap, else nearest turn within
    `max_gap` seconds, else the previous word's speaker."""
    turns = sorted(turns, key=lambda t: t.start)
    out: list[str | None] = []
    prev: str | None = None
    i0 = 0  # turns ending before the current word can be skipped (words are time-ordered)
    for w in words:
        while i0 < len(turns) and turns[i0].end < w.start - max_gap:
            i0 += 1
        best, best_ov = None, 0.0
        nearest, nearest_d = None, max_gap
        mid = (w.start + w.end) / 2
        for t in turns[i0:]:
            if t.start > w.end + max_gap:
                break
            ov = _overlap(w.start, w.end, t.start, t.end)
            if ov > best_ov:
                best, best_ov = t.speaker, ov
            d = 0.0 if t.start <= mid <= t.end else min(abs(mid - t.start), abs(mid - t.end))
            if d < nearest_d:
                nearest, nearest_d = t.speaker, d
        spk = best or nearest or prev
        out.append(spk)
        prev = spk
    return out


def build_utterances(
    words: list[Word], speakers: list[str | None], max_pause: float = 1.5, paragraph_s: float = 30.0
) -> list[Utterance]:
    """Group consecutive words into utterances, splitting on speaker change, long pauses,
    or (for long monologues) the first sentence end after `paragraph_s` seconds."""
    utts: list[Utterance] = []
    close = False
    for w, spk in zip(words, speakers):
        cur = utts[-1] if utts else None
        if cur is None or close or spk != cur.speaker or w.start - cur.end > max_pause:
            utts.append(Utterance(start=w.start, end=w.end, text="", speaker=spk, words=[]))
            cur = utts[-1]
        cur.words.append(w)
        cur.end = max(cur.end, w.end)
        close = cur.end - cur.start >= paragraph_s and w.text.rstrip().endswith((".", "?", "!"))
    for u in utts:
        u.text = "".join(w.text for w in u.words).strip()
    return [u for u in utts if u.text]


def friendly_speaker_names(utts: list[Utterance]) -> None:
    """Rename pyannote labels (SPEAKER_00…) to 'Speaker 1…' in order of first appearance."""
    mapping: dict[str, str] = {}
    for u in utts:
        if u.speaker is not None and u.speaker not in mapping:
            mapping[u.speaker] = f"Speaker {len(mapping) + 1}"
        if u.speaker is not None:
            u.speaker = mapping[u.speaker]
