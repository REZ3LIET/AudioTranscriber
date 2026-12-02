"""Runtime settings, read from environment variables (see README).

Privacy-relevant defaults are set here *before* any ML library is imported:
telemetry is disabled and the Hugging Face hub is put in offline mode unless
explicitly overridden (only `download_models.py` needs network access).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- privacy guards (must run before importing torch / pyannote / huggingface_hub) ---
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"  # pyannote 4 usage metrics (on by default)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach the network at runtime
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "models"))  # keep weights inside the project


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    host: str = os.environ.get("AT_HOST", "127.0.0.1")
    port: int = _int("AT_PORT", 8765)
    whisper_model: str = os.environ.get("AT_WHISPER_MODEL", "large-v3-turbo")
    device: str = os.environ.get("AT_DEVICE", "auto")  # auto | cuda | cpu
    compute_type: str = os.environ.get("AT_COMPUTE_TYPE", "auto")  # auto | int8_float16 | int8 | float16 ...
    diarization_model: str = os.environ.get(
        "AT_DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1"
    )
    max_upload_mb: int = _int("AT_MAX_UPLOAD_MB", 2048)
    # Finished results live in RAM only; purged after this many minutes (or on delete).
    result_ttl_min: int = _int("AT_RESULT_TTL_MIN", 60)


settings = Settings()
