"""Fast tests for alignment + export formatting (no models needed)."""
import json

from app.align import Turn, Word, assign_speakers, build_utterances, friendly_speaker_names
from app.formats import render

WORDS = [
    Word(0.0, 0.4, " Hello"), Word(0.5, 0.9, " there."),
    Word(1.2, 1.5, " Hi,"), Word(1.6, 2.0, " how"), Word(2.0, 2.3, " are"), Word(2.3, 2.6, " you?"),
    Word(6.0, 6.4, " Fine."),
]
TURNS = [Turn(0.0, 1.0, "SPEAKER_01"), Turn(1.1, 2.7, "SPEAKER_00"), Turn(5.9, 6.5, "SPEAKER_01")]


def utts():
    u = build_utterances(WORDS, assign_speakers(WORDS, TURNS))
    friendly_speaker_names(u)
    return u


def test_speaker_assignment_and_grouping():
    u = utts()
    assert [(x.speaker, x.text) for x in u] == [
        ("Speaker 1", "Hello there."), ("Speaker 2", "Hi, how are you?"), ("Speaker 1", "Fine."),
    ]
    assert u[1].start == 1.2 and u[1].end == 2.6


def test_word_outside_any_turn_uses_nearest_or_previous():
    words = [Word(0.0, 0.5, " a"), Word(1.2, 1.4, " b"), Word(10.0, 10.2, " c")]
    turns = [Turn(0.0, 1.0, "X"), Turn(1.5, 2.0, "Y")]
    assert assign_speakers(words, turns) == ["X", "Y", "Y"]  # b: nearest is Y (0.2s); c: carry previous


def test_pause_splits_same_speaker():
    words = [Word(0, 1, " one"), Word(5, 6, " two")]
    assert len(build_utterances(words, ["A", "A"])) == 2


def test_no_diarization():
    u = build_utterances(WORDS, [None] * len(WORDS))
    assert all(x.speaker is None for x in u)
    assert "Speaker" not in render("txt", [x.to_dict() for x in u])


def test_formats():
    d = [x.to_dict() for x in utts()]
    txt = render("txt", d, names={"Speaker 1": "Alice"})
    assert txt.startswith("[00:00] Alice: Hello there.")
    srt = render("srt", d)
    assert "00:00:01,200 --> 00:00:02,600" in srt and "[Speaker 2] Hi, how are you?" in srt
    vtt = render("vtt", d)
    assert vtt.startswith("WEBVTT") and "<v Speaker 1>Fine." in vtt
    js = json.loads(render("json", d, {"duration": 7}, {"Speaker 2": "Bob"}))
    assert js["utterances"][1]["speaker"] == "Bob" and js["meta"]["duration"] == 7


def test_long_utterance_split_into_cues():
    words = [Word(i * 0.5, i * 0.5 + 0.4, f" w{i}") for i in range(40)]
    d = [x.to_dict() for x in build_utterances(words, ["A"] * 40)]
    cues = [c for c in render("srt", d).split("\n\n") if c.strip()]
    assert len(cues) > 1


def test_cues_prefer_sentence_boundaries():
    words = [Word(0, 1, " Let's start with the"), Word(1, 2, " budget."), Word(2, 3, " Sure."), Word(3, 4, " Okay then")]
    d = [x.to_dict() for x in build_utterances(words, ["A"] * 4)]
    srt = render("srt", d)
    assert "Let's start with the budget.\n" in srt


def test_long_monologue_split_into_paragraphs():
    words = [Word(i, i + 0.9, " Sentence.") for i in range(70)]
    assert len(build_utterances(words, [None] * 70)) == 3
