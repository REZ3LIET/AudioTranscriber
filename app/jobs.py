"""In-memory job queue. One worker thread (a laptop GPU fits one job at a time).

Privacy: the uploaded file is deleted as soon as it has been decoded; results
exist only in RAM and are purged after `result_ttl_min` or on explicit delete.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field

from .audio import AudioError, decode
from .config import settings
from .engine import Cancelled, Engine, Options

log = logging.getLogger("transcriber")

ACTIVE = {"queued", "decoding", "transcribing", "diarizing"}


@dataclass
class Job:
    filename: str
    path: str | None
    opts: Options
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"
    progress: float = 0.0
    error: str | None = None
    result: dict | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel: bool = False

    def public(self, with_result: bool = True) -> dict:
        d = {
            "id": self.id, "filename": self.filename, "status": self.status,
            "progress": round(self.progress, 3), "error": self.error,
            "created": self.created, "started": self.started, "finished": self.finished,
        }
        if with_result and self.result is not None:
            d["result"] = self.result
        return d


def _shred(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as e:  # pragma: no cover
            log.error("Failed to delete upload %s: %s", path, e)


class JobManager:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True, name="worker").start()
        threading.Thread(target=self._janitor, daemon=True, name="janitor").start()

    def submit(self, job: Job) -> Job:
        with self._lock:
            self.jobs[job.id] = job
        self._q.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        return [j.public(with_result=False) for j in sorted(self.jobs.values(), key=lambda j: j.created)]

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job and job.status in ACTIVE:
            job.cancel = True
            if job.status == "queued":
                self._finish(job, "cancelled")
            return True
        return False

    def delete(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        job.cancel = True
        with self._lock:
            self.jobs.pop(job_id, None)
        if job.status not in ACTIVE or job.status == "queued":
            _shred(job.path)  # otherwise the worker deletes it in its finally-block
        job.result = None
        return True

    def _finish(self, job: Job, status: str, error: str | None = None) -> None:
        job.status, job.error, job.finished = status, error, time.time()
        _shred(job.path)
        job.path = None

    def _worker(self) -> None:
        try:
            self.engine.warmup()
        except Exception:  # noqa: BLE001
            log.exception("Model warm-up failed")
        while True:
            job = self.jobs.get(self._q.get())
            if job is None or job.status != "queued" or job.cancel:
                continue
            job.started = time.time()
            try:
                job.status = "decoding"
                audio = decode(job.path)
                _shred(job.path)  # audio now lives only in RAM
                job.path = None

                def progress(stage: str, frac: float) -> None:
                    if stage != "done":
                        job.status = stage
                    job.progress = frac

                job.result = self.engine.run(audio, job.opts, progress, lambda: job.cancel)
                del audio
                self._finish(job, "done")
                log.info("Job %s done in %.1fs", job.id[:8], job.finished - job.started)
            except Cancelled:
                self._finish(job, "cancelled")
            except AudioError as e:
                self._finish(job, "error", str(e))
            except Exception as e:  # noqa: BLE001
                log.exception("Job %s failed", job.id[:8])
                self._finish(job, "error", f"{type(e).__name__}: {e}")
            finally:
                _shred(job.path)

    def _janitor(self) -> None:
        while True:
            time.sleep(60)
            cutoff = time.time() - settings.result_ttl_min * 60
            for j in list(self.jobs.values()):
                if j.finished and j.finished < cutoff:
                    self.delete(j.id)
