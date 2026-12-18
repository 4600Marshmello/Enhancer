"""
Shared enhancement queue.

Features:
- FIFO worker allocation
- Queue position reporting
- Active job tracking
- Historical processing estimates
- Telegram queue and execution supervision
- Interrupted Telegram job recovery
- Existing website submit() compatibility
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import statistics
import time

from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from core import realesrgan, utils
from core.database import db
from core.info import settings


log = logging.getLogger(__name__)

JobHandler = Callable[[], Awaitable[None]]


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


QUEUE_TIMEOUT = max(
    10,
    _integer("QUEUE_TIMEOUT_SECONDS", 1800),
)

JOB_TIMEOUT = max(
    5,
    _integer("JOB_TIMEOUT_SECONDS", 600),
)

JOB_TIMEOUT_4K = max(
    5,
    _integer("JOB_TIMEOUT_4K_SECONDS", 900),
)

JOB_TIMEOUT_8K = max(
    5,
    _integer("JOB_TIMEOUT_8K_SECONDS", 1800),
)

RECOVERY_INTERVAL = max(
    15,
    _integer("JOB_RECOVERY_INTERVAL_SECONDS", 30),
)


def timeout_for_mode(mode: str) -> int:
    if mode == "4k":
        return JOB_TIMEOUT_4K

    if mode == "8k":
        return JOB_TIMEOUT_8K

    return JOB_TIMEOUT


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class JobQueue:
    def __init__(self, workers: int = 1) -> None:
        self._worker_count = max(1, int(workers))

        self._semaphore = asyncio.Semaphore(
            self._worker_count
        )

        self._waiting: dict[str, str] = {}
        self._active: dict[str, dict] = {}

        self._tasks: set[asyncio.Task] = set()

        self._history = defaultdict(
            lambda: deque(maxlen=30)
        )

        self._maintenance: asyncio.Task | None = None
        self._recovery: asyncio.Task | None = None

        self._running = False
        self._started_at = utcnow()

    @property
    def pending(self) -> int:
        return len(self._waiting)

    @property
    def active(self) -> int:
        return len(self._active)

    @property
    def workers(self) -> int:
        return self._worker_count

    @property
    def running(self) -> bool:
        return self._running

    async def start(self) -> None:
        if self._running:
            return

        self._running = True
        self._started_at = utcnow()

        self._semaphore = asyncio.Semaphore(
            self._worker_count
        )

        await self._load_history()

        self._maintenance = asyncio.create_task(
            self._maintenance_loop(),
            name="enhancer-maintenance",
        )

        self._recovery = asyncio.create_task(
            self._recovery_loop(),
            name="enhancer-recovery",
        )

        log.info(
            "QUEUE_STARTED workers=%d queue_timeout=%ds "
            "normal_timeout=%ds 4k_timeout=%ds 8k_timeout=%ds",
            self._worker_count,
            QUEUE_TIMEOUT,
            JOB_TIMEOUT,
            JOB_TIMEOUT_4K,
            JOB_TIMEOUT_8K,
        )

    async def stop(self) -> None:
        if not self._running:
            return

        self._running = False

        log.info(
            "QUEUE_STOPPING waiting=%d active=%d",
            self.pending,
            self.active,
        )

        service_tasks = [
            task
            for task in (
                self._maintenance,
                self._recovery,
            )
            if task is not None
        ]

        for task in service_tasks:
            task.cancel()

        if service_tasks:
            await asyncio.gather(
                *service_tasks,
                return_exceptions=True,
            )

        tasks = list(self._tasks)

        for task in tasks:
            task.cancel()

        if tasks:
            await asyncio.gather(
                *tasks,
                return_exceptions=True,
            )

        self._tasks.clear()
        self._waiting.clear()
        self._active.clear()

        self._maintenance = None
        self._recovery = None

        try:
            realesrgan.hub.unload()
        except Exception:
            log.exception("MODEL_UNLOAD_FAILED")

        log.info("QUEUE_STOPPED")

    def spawn(
        self,
        coroutine,
        name: str,
    ) -> asyncio.Task:
        """
        Keep a strong reference to background supervisors.
        """

        if not self._running:
            coroutine.close()
            raise RuntimeError(
                "The enhancement queue is not running."
            )

        task = asyncio.create_task(
            coroutine,
            name=name,
        )

        self._tasks.add(task)

        def finished(completed: asyncio.Task) -> None:
            self._tasks.discard(completed)

            if completed.cancelled():
                return

            error = completed.exception()

            if error is not None:
                log.error(
                    "BACKGROUND_TASK_FAILED name=%s",
                    completed.get_name(),
                    exc_info=(
                        type(error),
                        error,
                        error.__traceback__,
                    ),
                )

        task.add_done_callback(finished)

        return task

    def position(self, job_id: str) -> int:
        if job_id in self._active:
            return 0

        for index, key in enumerate(
            self._waiting,
            start=1,
        ):
            if key == job_id:
                return index

        return -1

    def contains(self, job_id: str) -> bool:
        return (
            job_id in self._waiting
            or job_id in self._active
        )

    def record_duration(
        self,
        mode: str,
        seconds: float,
    ) -> None:
        if 0 < seconds < 86400:
            self._history[mode].append(
                float(seconds)
            )

    def expected_duration(
        self,
        mode: str,
    ) -> float | None:
        samples = self._history.get(mode)

        if not samples:
            return None

        return float(
            statistics.median(samples)
        )

    def estimated_wait(
        self,
        job_id: str,
    ) -> float | None:
        if job_id in self._active:
            return 0.0

        if job_id not in self._waiting:
            return None

        slots = []

        now = time.monotonic()

        for item in self._active.values():
            estimate = self.expected_duration(
                item["mode"]
            )

            if estimate is None:
                slots.append(None)
            else:
                elapsed = now - item["started"]

                slots.append(
                    max(
                        1.0,
                        estimate - elapsed,
                    )
                )

        while len(slots) < self._worker_count:
            slots.append(0.0)

        for key, mode in self._waiting.items():
            known_slots = [
                (value, index)
                for index, value in enumerate(slots)
                if value is not None
            ]

            if not known_slots:
                return None

            remaining, index = min(
                known_slots
            )

            if key == job_id:
                if (
                    remaining > 0
                    and any(
                        value is None
                        for value in slots
                    )
                ):
                    return None

                return remaining

            duration = self.expected_duration(
                mode
            )

            if duration is None:
                slots[index] = None
            else:
                slots[index] += duration

        return None

    @asynccontextmanager
    async def slot(
        self,
        job_id: str,
        mode: str = "auto",
        queue_timeout: int | None = None,
    ):
        """
        Reserve one processing slot.

        Waiting tasks are removed immediately if cancelled or
        if their queue deadline expires.
        """

        if not self._running:
            raise RuntimeError(
                "The enhancement service is stopping."
            )

        if self.contains(job_id):
            raise RuntimeError(
                "This job is already in the queue."
            )

        self._waiting[job_id] = mode

        acquired = False

        log.info(
            "JOB_QUEUED id=%s mode=%s position=%d "
            "waiting=%d active=%d",
            job_id,
            mode,
            self.position(job_id),
            self.pending,
            self.active,
        )

        try:
            if queue_timeout is None:
                await self._semaphore.acquire()
            else:
                async with asyncio.timeout(
                    queue_timeout
                ):
                    await self._semaphore.acquire()

            acquired = True

            self._waiting.pop(job_id, None)

            self._active[job_id] = {
                "mode": mode,
                "started": time.monotonic(),
            }

            log.info(
                "JOB_STARTED id=%s mode=%s "
                "waiting=%d active=%d",
                job_id,
                mode,
                self.pending,
                self.active,
            )

            yield

        finally:
            self._waiting.pop(job_id, None)

            self._active.pop(job_id, None)

            if acquired:
                self._semaphore.release()

            log.info(
                "JOB_RELEASED id=%s waiting=%d active=%d",
                job_id,
                self.pending,
                self.active,
            )

    async def submit(
        self,
        job_id: str,
        handler: JobHandler,
    ) -> None:
        """
        Backwards-compatible website queue submission.

        Telegram jobs use slot() directly so their progress
        supervisor can also monitor time spent waiting.
        """

        job = await db.get_job(job_id)

        mode = (
            job.get("mode", "auto")
            if job
            else "auto"
        )

        await db.update_job(
            job_id,
            status="queued",
        )

        async def runner() -> None:
            try:
                async with self.slot(
                    job_id,
                    mode,
                ):
                    started = time.monotonic()

                    await handler()

                    finished = await db.get_job(
                        job_id
                    )

                    if (
                        finished
                        and finished.get("status") == "done"
                    ):
                        self.record_duration(
                            mode,
                            time.monotonic() - started,
                        )

            except asyncio.CancelledError:
                raise

            except Exception:
                log.exception(
                    "WEB_JOB_CRASHED id=%s",
                    job_id,
                )

                await db.update_job(
                    job_id,
                    status="failed",
                    error=(
                        "The enhancement worker encountered "
                        "an unexpected error."
                    ),
                )

            finally:
                utils.gc_hint()

        self.spawn(
            runner(),
            name=f"web-job-{job_id}",
        )

    async def _load_history(self) -> None:
        try:
            cursor = db.jobs.find(
                {
                    "status": "done",
                    "processing_seconds": {
                        "$gt": 0,
                    },
                },
                {
                    "mode": 1,
                    "processing_seconds": 1,
                },
            ).sort(
                "updated_at",
                -1,
            ).limit(200)

            async for item in cursor:
                mode = item.get(
                    "mode",
                    "auto",
                )

                if len(self._history[mode]) >= 30:
                    continue

                self.record_duration(
                    mode,
                    float(
                        item["processing_seconds"]
                    ),
                )

            log.info(
                "QUEUE_HISTORY_LOADED modes=%s",
                list(self._history.keys()),
            )

        except Exception:
            log.exception(
                "QUEUE_HISTORY_LOAD_FAILED"
            )

    async def _recovery_loop(self) -> None:
        """
        Recover interrupted Telegram jobs after restart.

        Intended for one application instance sharing one
        in-memory worker queue.
        """

        await asyncio.sleep(10)

        while True:
            try:
                if settings.bot_enabled:
                    from core.clients import get_bot

                    bot = get_bot()

                    if (
                        bot is not None
                        and getattr(
                            bot,
                            "is_initialized",
                            False,
                        )
                    ):
                        from handlers.callbacks import (
                            recover_interrupted_jobs,
                        )

                        await recover_interrupted_jobs(
                            bot,
                            self._started_at,
                        )

            except asyncio.CancelledError:
                raise

            except Exception:
                log.exception(
                    "JOB_RECOVERY_FAILED"
                )

            await asyncio.sleep(
                RECOVERY_INTERVAL
            )

    async def _maintenance_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(
                    settings.CLEANUP_INTERVAL_SECONDS
                )

                minimum_age = (
                    max(
                        JOB_TIMEOUT,
                        JOB_TIMEOUT_4K,
                        JOB_TIMEOUT_8K,
                    ) // 60
                    + 15
                )

                cleanup_age = max(
                    settings.RESULT_TTL_MINUTES * 2,
                    minimum_age,
                )

                await asyncio.to_thread(
                    utils.clean_temp_dir,
                    cleanup_age,
                )

                realesrgan.hub.maybe_unload()

                log.info(
                    "QUEUE_MAINTENANCE waiting=%d "
                    "active=%d workers=%d",
                    self.pending,
                    self.active,
                    self.workers,
                )

            except asyncio.CancelledError:
                raise

            except Exception:
                log.exception(
                    "QUEUE_MAINTENANCE_FAILED"
                )


job_queue = JobQueue(
    workers=settings.WORKERS
)
