"""Render a transcript (list of utterance dicts) to TXT / SRT / VTT / JSON."""
from __future__ import annotations

import json

FORMATS = {
    "txt": "text/plain",
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "json": "application/json",
}


def _ts(seconds: float, sep: str) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def _name(u: dict, names: dict[str, str]) -> str | None:
    spk = u.get("speaker")
    return names.get(spk, spk) if spk else None


def _cues(utts: list[dict], max_chars: int = 84, max_dur: float = 6.0):
    """Split utterances into subtitle-sized cues using word timestamps."""
    for u in utts:
        words = u.get("words") or []
        if not words:
            yield u["start"], u["end"], u["text"], u
            continue
        buf: list[dict] = []
        for w in words:
            text = "".join(x["text"] for x in buf + [w]).strip()
            if buf and (len(text) > max_chars or w["end"] - buf[0]["start"] > max_dur):
                yield buf[0]["start"], buf[-1]["end"], "".join(x["text"] for x in buf).strip(), u
                buf = []
            buf.append(w)
            # Prefer ending a cue at a sentence boundary once it has some substance.
            if w["text"].rstrip().endswith((".", "?", "!")) and len("".join(x["text"] for x in buf)) >= 24:
                yield buf[0]["start"], buf[-1]["end"], "".join(x["text"] for x in buf).strip(), u
                buf = []
        if buf:
            yield buf[0]["start"], buf[-1]["end"], "".join(x["text"] for x in buf).strip(), u


def render(fmt: str, utts: list[dict], meta: dict | None = None, names: dict[str, str] | None = None) -> str:
    names = names or {}
    if fmt == "txt":
        lines = []
        for u in utts:
            who = _name(u, names)
            lines.append(f"[{_clock(u['start'])}] " + (f"{who}: " if who else "") + u["text"])
        return "\n\n".join(lines) + "\n"
    if fmt in ("srt", "vtt"):
        sep = "," if fmt == "srt" else "."
        out = ["WEBVTT", ""] if fmt == "vtt" else []
        for i, (s, e, text, u) in enumerate(_cues(utts), 1):
            who = _name(u, names)
            if fmt == "srt":
                out.append(str(i))
                body = f"[{who}] {text}" if who else text
            else:
                body = f"<v {who}>{text}" if who else text
            out += [f"{_ts(s, sep)} --> {_ts(e, sep)}", body, ""]
        return "\n".join(out)
    if fmt == "json":
        renamed = [{**u, "speaker": _name(u, names)} for u in utts]
        return json.dumps({"meta": meta or {}, "utterances": renamed}, ensure_ascii=False, indent=2)
    raise ValueError(f"Unknown format: {fmt}")
