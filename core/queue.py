"""Shared asyncio job queue with a periodic temp-file and model cleanup loop."""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from core import realesrgan, utils
from core.database import db
from core.info import settings

log = logging.getLogger(__name__)

JobHandler = Callable[[], Awaitable[None]]


class JobQueue:
    """Bounded-concurrency worker pool in front of a simple asyncio.Queue."""

    def __init__(self, workers: int = 1) -> None:
        self._worker_count = max(1, int(workers))
        self._queue: asyncio.Queue[tuple[str, JobHandler]] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._maintenance: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._tasks = [
            asyncio.create_task(self._worker(i), name=f"enhancer-worker-{i}")
            for i in range(self._worker_count)
        ]
        self._maintenance = asyncio.create_task(self._maintenance_loop(), name="enhancer-cleanup")
        log.info("Job queue started with %d worker(s)", self._worker_count)

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        for task in self._tasks + ([self._maintenance] if self._maintenance else []):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._maintenance is not None:
            await asyncio.gather(self._maintenance, return_exceptions=True)
        self._tasks.clear()
        self._maintenance = None
        realesrgan.hub.unload()
        log.info("Job queue stopped")

    async def submit(self, job_id: str, handler: JobHandler) -> None:
        await db.update_job(job_id, status="queued")
        await self._queue.put((job_id, handler))
        log.info("Job %s queued (size=%d)", job_id, self._queue.qsize())

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    async def _worker(self, index: int) -> None:
        while True:
            job_id, handler = await self._queue.get()
            try:
                await handler()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a worker must never die
                log.exception("Worker %d: job %s crashed", index, job_id)
                try:
                    await db.update_job(job_id, status="failed", error=str(exc)[:500])
                except Exception:  # noqa: BLE001
                    log.exception("Could not mark job %s as failed", job_id)
            finally:
                self._queue.task_done()
                utils.gc_hint()

    async def _maintenance_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(settings.CLEANUP_INTERVAL_SECONDS)
                utils.clean_temp_dir(settings.RESULT_TTL_MINUTES * 2)
                realesrgan.hub.maybe_unload()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("Maintenance loop error")


job_queue = JobQueue(workers=settings.WORKERS)
