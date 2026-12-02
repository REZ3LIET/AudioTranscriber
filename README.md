---
title: AudoTranscriber: local, private audio transcription with speaker labels
date: 2026-11-22
status: working (transcription verified end-to-end; diarization pending model download, see A1)
entrypoints: [run.sh, setup.sh, download_models.py, app/main.py, app/cli.py]
url: http://127.0.0.1:8765
verification: "8 unit tests pass; E2E 19.4 s clip → transcript in 0.8 s on RTX 4050 (6 GB), large-v3-turbo int8_float16"
---

# AudoTranscriber

Drag an audio or video file into a localhost web page and get a timestamped transcript.
Each line is labelled with its speaker. You can download it as TXT, SRT, VTT or JSON.
**Everything runs on this machine. No audio, text or metadata is sent to any API.**

| Stage | Model | Runs on |
|---|---|---|
| Speech → text | Whisper `large-v3-turbo` via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2, int8) | GPU (CPU fallback) |
| Who spoke when | [pyannote](https://github.com/pyannote/pyannote-audio) `speaker-diarization-community-1` | GPU (CPU fallback) |
| Decoding | ffmpeg | CPU |

## Quick start

```bash
sudo apt install ffmpeg            # or: brew install ffmpeg
./setup.sh                         # venv + deps + one-time model download (asks for HF token, see below)
./run.sh                           # → open http://127.0.0.1:8765
```

**One-time Hugging Face step, needed only for speaker labels.** The diarization model is free but
gated. (1) Log in at huggingface.co and accept the conditions on
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
(2) Create a *read* token at <https://huggingface.co/settings/tokens>. (3) Run
`.venv/bin/python download_models.py` and paste the token when asked. The token is used once to download
the weights and is not stored by this tool. Without this step, transcription still works and
speakers are simply not labelled.

### CLI (no server)

```bash
.venv/bin/python -m app.cli meeting.m4a -f srt -o meeting.srt --speakers 2
.venv/bin/python -m app.cli interview.mp3 --language hi --translate     # Hindi → English text
```

## Using the web UI

- **Drop files** (several at once is fine). They queue and run one at a time.
- **Options**: language (auto-detect by default), *Translate to English*, *Identify speakers*
  (giving the exact or min/max speaker count improves accuracy), and *Vocabulary hints*.
  Hints are names and jargon Whisper should spell correctly.
- **Transcript view**: click a timestamp to play from that point. The current line is highlighted during
  playback. Rename "Speaker 1" etc. inline, and renamed speakers are used in exports. Search the text.
  Words with a dotted underline are ones Whisper was less than 50% confident about.
- **Download / Copy** in TXT, SRT, VTT (with `<v Speaker>` voice tags) or JSON (word-level timings).
- **Delete** removes the transcript from server memory immediately.

## Privacy design

| Guard | Where |
|---|---|
| Server binds to `127.0.0.1` only. Requests whose `Host` isn't localhost get `400`, which blocks DNS-rebinding attacks from malicious web pages | `run.sh`, `app/main.py` |
| `HF_HUB_OFFLINE=1` at runtime, so no network calls even to fetch models | `app/config.py` |
| Telemetry off: `PYANNOTE_METRICS_ENABLED=false` (pyannote 4 sends usage metrics **by default**), `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` | `app/config.py` |
| Upload is written to a private `0700` temp dir, **deleted right after decoding**. Audio then lives only in RAM | `app/jobs.py` |
| Transcripts are kept **in RAM only** (no DB, no files) and purged after 60 min (`AT_RESULT_TTL_MIN`) or on Delete | `app/jobs.py` |
| No access log (filenames aren't logged). The UI has no external scripts, fonts or CDNs. Playback uses the file already in your browser | `run.sh`, `app/static/index.html` |
| Model weights stay inside the project (`./models`) | `HF_HOME` in `app/config.py` |

Restarting the server erases all transcripts, so download what you need first.

## Configuration (environment variables)

| Var | Default | Notes |
|---|---|---|
| `AT_PORT` / `AT_HOST` | `8765` / `127.0.0.1` | Don't bind to `0.0.0.0` unless you mean to expose it on your network. If you do, add the hostname to `AT_ALLOWED_HOSTS` |
| `AT_WHISPER_MODEL` | `large-v3-turbo` | `large-v3` is slightly more accurate and about 2× slower. `small` and `medium` suit CPU-only use. Run `download_models.py --whisper <name>` first |
| `AT_DEVICE` / `AT_COMPUTE_TYPE` | `auto` | `cuda` + `int8_float16` on GPU, `cpu` + `int8` otherwise |
| `AT_MAX_UPLOAD_MB` | `2048` | |
| `AT_RESULT_TTL_MIN` | `60` | Minutes a finished transcript stays in memory |

## How it works

```
upload ─► temp file ─► ffmpeg → 16 kHz mono float32 (RAM) ─► temp file deleted
          ─► Whisper (VAD-filtered, word timestamps)            ┐
          ─► pyannote diarization → speaker turns (no overlap)  ├─► each word gets the speaker turn
                                                                ┘   it overlaps most → utterances
          ─► split on speaker change / pause > 1.5 s / sentence end after 30 s ─► UI + exports
```

Code map: `app/engine.py` (models + pipeline), `app/align.py` (word↔speaker merge, pure functions),
`app/formats.py` (exports), `app/jobs.py` (queue, cleanup), `app/main.py` (HTTP API, docs at
`/api/docs`), `app/static/index.html` (UI), `tests/test_core.py`.

**GPU note:** torch ships CUDA 13 here, while CTranslate2 needs the CUDA 12 cuBLAS. `nvidia-cublas-cu12` is
installed from pip and preloaded in `engine.py`, so `LD_LIBRARY_PATH` doesn't need changing. torch must be imported before
`faster_whisper` so the two share one cuDNN.

## Limitations

- Diarization struggles with heavily overlapping speech and very similar voices. Giving the speaker
  count helps.
- Whisper can hallucinate on long silence or music. The VAD filter reduces this but doesn't eliminate it.
  Low-confidence words are underlined in the UI.
- One job runs at a time (6 GB VRAM). Others queue.
- Results don't survive a server restart (by design, see D4).

## Decisions log

| ID | Date | Question | Decision |
|---|---|---|---|
| D1 | 2026-11-22 | Speaker diarization? | **Yes, pyannote** (best local accuracy). Needs a one-time HF token to download weights. Inference is offline |
| D2 | 2026-11-22 | Detect/redact PII in transcripts (local NER)? | **No redaction.** Privacy comes from nothing leaving the machine |
| D3 | 2026-11-22 | Inputs: file upload / browser mic / live streaming? | **File upload only** |
| D4 | 2026-11-22 | Persist transcripts? | **Ephemeral**: in-memory only, user downloads. Uploads deleted after decoding |
| D5 | 2026-11-22 | ASR engine (inference) | faster-whisper `large-v3-turbo` int8: about 1.5 GB VRAM, near large-v3 accuracy, fits alongside pyannote in 6 GB |
| D6 | 2026-11-22 | Default port (inference) | 8765, because 8000 was already in use on this machine |
| D7 | 2026-11-22 | API-based services | None used, so no confirmation was needed |

## Action items

| ID | Item | Status |
|---|---|---|
| A1 | Accept the pyannote model conditions + run `download_models.py` with an HF token, then re-run an E2E test with speakers | **pending (user)** |
| A2 | Optional later: browser mic recording, live streaming, PII redaction toggle, local history | proposed |
