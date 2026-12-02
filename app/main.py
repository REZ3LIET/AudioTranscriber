"""FastAPI server: upload -> queue -> poll -> export. Serves the single-page UI."""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from .config import settings  # noqa: I001  (first: privacy env vars)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .audio import ffmpeg_available
from .engine import Engine, Options
from .formats import FORMATS, render
from .jobs import Job, JobManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("transcriber")

STATIC = Path(__file__).parent / "static"
UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="audotranscriber-"))  # mode 0700, removed on shutdown
os.chmod(UPLOAD_DIR, 0o700)

engine = Engine()
manager: JobManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    manager = JobManager(engine)
    yield
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)


app = FastAPI(title="AudoTranscriber", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
# Reject requests whose Host header isn't local (blocks DNS-rebinding attacks from web pages).
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", *os.environ.get("AT_ALLOWED_HOSTS", "").split(",")],
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return {"ffmpeg": ffmpeg_available(), "max_upload_mb": settings.max_upload_mb, **engine.status()}


def _opt_int(v: str | None) -> int | None:
    v = (v or "").strip()
    if not v:
        return None
    n = int(v)
    if not 1 <= n <= 50:
        raise HTTPException(422, "Speaker counts must be between 1 and 50.")
    return n


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    language: str = Form(""),
    task: str = Form("transcribe"),
    diarize: bool = Form(True),
    num_speakers: str = Form(""),
    min_speakers: str = Form(""),
    max_speakers: str = Form(""),
    initial_prompt: str = Form(""),
):
    if task not in ("transcribe", "translate"):
        raise HTTPException(422, "task must be 'transcribe' or 'translate'")
    opts = Options(
        language=language.strip() or None, task=task, diarize=diarize,
        num_speakers=_opt_int(num_speakers), min_speakers=_opt_int(min_speakers),
        max_speakers=_opt_int(max_speakers), initial_prompt=initial_prompt.strip() or None,
    )
    suffix = Path(file.filename or "").suffix[:10]
    fd, path = tempfile.mkstemp(dir=UPLOAD_DIR, suffix=suffix)
    limit, size = settings.max_upload_mb * 1024 * 1024, 0
    try:
        with os.fdopen(fd, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit.")
                f.write(chunk)
    except BaseException:
        os.remove(path)
        raise
    job = manager.submit(Job(filename=file.filename or "audio", path=path, opts=opts))
    return job.public()


@app.get("/api/jobs")
def list_jobs():
    return manager.list()


def _job(job_id: str) -> Job:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found (it may have expired or been deleted).")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _job(job_id).public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return {"cancelled": manager.cancel(_job(job_id).id)}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    return {"deleted": manager.delete(_job(job_id).id)}


class ExportRequest(BaseModel):
    format: str = "txt"
    speaker_names: dict[str, str] = {}


@app.post("/api/jobs/{job_id}/export")
def export(job_id: str, req: ExportRequest):
    job = _job(job_id)
    if job.result is None:
        raise HTTPException(409, "Transcript is not ready.")
    if req.format not in FORMATS:
        raise HTTPException(422, f"format must be one of {list(FORMATS)}")
    body = render(req.format, job.result["utterances"], job.result["meta"], req.speaker_names)
    stem = Path(job.filename).stem or "transcript"
    return Response(
        body, media_type=FORMATS[req.format] + "; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(stem)}.{req.format}",
                 "Cache-Control": "no-store"},
    )
