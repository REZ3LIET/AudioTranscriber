"""One-time model download. This is the ONLY step that uses the network.

Only model weights are downloaded. No audio is sent anywhere. Afterwards the
server runs with HF_HUB_OFFLINE=1.

    python download_models.py                 # Whisper + diarization (asks for HF token)
    python download_models.py --no-diarization
"""
import argparse
import getpass
import os

from pathlib import Path


def _load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))


_load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from app.config import settings  # noqa: E402  (sets HF_HOME=./models, disables telemetry)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whisper", default=settings.whisper_model, help="faster-whisper model name")
    ap.add_argument("--no-diarization", action="store_true")
    args = ap.parse_args()

    from faster_whisper import download_model

    print(f"→ Downloading Whisper '{args.whisper}' into {os.environ['HF_HOME']} …")
    print("  ", download_model(args.whisper))

    if args.no_diarization:
        return
    print(f"\n→ Diarization model '{settings.diarization_model}' is gated (free).")
    print("  1. Create a Hugging Face account and accept the conditions at")
    print(f"     https://huggingface.co/{settings.diarization_model}")
    print("  2. Create a READ token at https://huggingface.co/settings/tokens")
    token = os.environ.get("HF_TOKEN") or getpass.getpass("  Paste HF token (input hidden): ").strip()

    from pyannote.audio import Pipeline

    from huggingface_hub.errors import GatedRepoError

    try:
        p = Pipeline.from_pretrained(settings.diarization_model, token=token)
    except GatedRepoError:
        raise SystemExit(
            "✗ Token is valid but this account hasn't accepted the model conditions.\n"
            f"  Open https://huggingface.co/{settings.diarization_model}, fill the short form "
            "while logged in, then re-run this script."
        )
    if p is None:
        raise SystemExit("Download failed. Did you accept the model conditions with this account?")
    print("   ✓ diarization pipeline cached (the token is not stored by this tool)")
    print("\nDone. Start the server with ./run.sh")


if __name__ == "__main__":
    main()
