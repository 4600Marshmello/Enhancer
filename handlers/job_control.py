"""
Telegram enhancement callbacks.

Features:
- Correct progress message tracking
- Live Telegram progress edits
- Real download and upload measurements
- Real image-processing tile measurements
- Queue position and estimated waiting time
- /status command
- Inline Check Status button
- Per-job deadlines
- Isolated enhancement subprocess
- Terminal message replacement
- Interrupted-job recovery
- Detailed stage logging
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import logging
import os
import sys
import time

from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from pyrogram import Client, filters
from pyrogram.enums import ParseMode
from pyrogram.errors import (
    FloodWait,
    MessageNotModified,
)
from pyrogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from core import utils
from core.base import (
    MODE_LABELS,
    MODES,
    EnhanceError,
)
from core.database import db
from core.info import settings
from core.queue import (
    QUEUE_TIMEOUT,
    job_queue,
    timeout_for_mode,
)

from plugins.commands import _help_text
from plugins.forcesub import (
    invite_link,
    is_subscribed,
)
from plugins.limits import user_key


log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


PROGRESS_INTERVAL = max(
    3,
    _integer("PROGRESS_INTERVAL_SECONDS", 5),
)

EDIT_TIMEOUT = max(
    5,
    _integer("PROGRESS_EDIT_TIMEOUT_SECONDS", 12),
)

DB_TIMEOUT = max(
    3,
    _integer("JOB_DB_TIMEOUT_SECONDS", 8),
)

PREVIEW_TIMEOUT = max(
    5,
    _integer("PREVIEW_TIMEOUT_SECONDS", 20),
)


LIVE_JOBS: dict[str, "LiveJob"] = {}

SUBMITTING: set[str] = set()


STAGE_ICONS = {
    "Queued": "⏳",
    "Downloading": "📥",
    "Validating": "🔍",
    "Analyzing": "🔍",
    "Enhancing": "✨",
    "Finalizing": "🎨",
    "Uploading": "📤",
    "Completed": "✅",
    "Failed": "❌",
}


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def escape(value) -> str:
    return html.escape(
        str(value),
        quote=False,
    )


def duration(seconds: float | int) -> str:
    seconds = max(
        0,
        int(seconds),
    )

    hours, remaining = divmod(
        seconds,
        3600,
    )

    minutes, seconds = divmod(
        remaining,
        60,
    )

    if hours:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return (
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


def progress_bar(percent: int) -> str:
    percent = max(
        0,
        min(100, int(percent)),
    )

    filled = percent // 10

    if percent == 100:
        filled = 10

    return (
        "█" * filled
        + "░" * (10 - filled)
    )


def status_keyboard(
    job_id: str,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "🔄 Check Status",
                    callback_data=f"status:{job_id}",
                )
            ]
        ]
    )


def output_suffix(mode: str) -> str:
    if mode in ("4k", "8k"):
        return ".jpg"

    return ".png"


async def persist(
    job_id: str,
    **fields,
) -> bool:
    """
    Bounded database update.

    Direct collection usage makes write failures observable.
    """

    fields["updated_at"] = utcnow()

    try:
        async with asyncio.timeout(DB_TIMEOUT):
            result = await db.jobs.update_one(
                {"_id": job_id},
                {"$set": fields},
            )

        if result.matched_count != 1:
            log.error(
                "JOB_DATABASE_RECORD_MISSING id=%s",
                job_id,
            )

            return False

        return True

    except Exception:
        log.exception(
            "JOB_DATABASE_WRITE_FAILED id=%s",
            job_id,
        )

        return False


async def safe_answer(
    query: CallbackQuery,
    text: str = "",
    alert: bool = False,
) -> None:
    try:
        async with asyncio.timeout(5):
            await query.answer(
                text[:195],
                show_alert=alert,
            )

    except Exception:
        log.warning(
            "CALLBACK_ANSWER_FAILED",
            exc_info=True,
        )


async def edit_message(
    client: Client,
    chat_id: int,
    message_id: int,
    text: str,
    job_id: str,
    terminal: bool = False,
) -> bool:
    """
    Edit the original bot-owned mode selection message.

    Terminal updates receive retries.
    """

    attempts = 3 if terminal else 1

    for attempt in range(attempts):
        try:
            async with asyncio.timeout(
                EDIT_TIMEOUT
            ):
                await client.edit_message_text(
                    chat_id,
                    message_id,
                    text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=(
                        None
                        if terminal
                        else status_keyboard(job_id)
                    ),
                    disable_web_page_preview=True,
                )

            return True

        except MessageNotModified:
            return True

        except FloodWait as exc:
            wait = max(
                1,
                int(exc.value),
            )

            log.warning(
                "PROGRESS_FLOOD_WAIT id=%s seconds=%d "
                "terminal=%s",
                job_id,
                wait,
                terminal,
            )

            if (
                not terminal
                or wait > 30
                or attempt == attempts - 1
            ):
                return False

            await asyncio.sleep(wait + 1)

        except asyncio.CancelledError:
            raise

        except Exception:
            log.warning(
                "PROGRESS_EDIT_FAILED id=%s "
                "message_id=%s attempt=%d terminal=%s",
                job_id,
                message_id,
                attempt + 1,
                terminal,
                exc_info=True,
            )

            if attempt < attempts - 1:
                await asyncio.sleep(
                    1 + attempt
                )

    return False


async def deliver_terminal(
    client: Client,
    chat_id: int,
    message_id: int,
    job_id: str,
    text: str,
) -> bool:
    """
    Replace the existing progress message.

    If Telegram rejects the edit, send a separate terminal
    notification and try to remove the stale message.
    """

    edited = await edit_message(
        client=client,
        chat_id=chat_id,
        message_id=message_id,
        text=text,
        job_id=job_id,
        terminal=True,
    )

    if edited:
        return True

    try:
        async with asyncio.timeout(
            EDIT_TIMEOUT
        ):
            await client.send_message(
                chat_id,
                text,
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )

        log.warning(
            "TERMINAL_FALLBACK_SENT id=%s",
            job_id,
        )

        try:
            async with asyncio.timeout(5):
                await client.delete_messages(
                    chat_id,
                    message_id,
                )

        except Exception:
            log.warning(
                "STALE_PROGRESS_DELETE_FAILED id=%s",
                job_id,
                exc_info=True,
            )

        return True

    except Exception:
        log.exception(
            "TERMINAL_NOTIFICATION_FAILED id=%s",
            job_id,
        )

        return False


@dataclass
class LiveJob:
    client: Client
    job_id: str
    user_id: int
    chat_id: int
    message_id: int
    mode: str
    file_id: str

    stage: str = "Queued"
    percent: int = 0

    created: float = field(
        default_factory=time.monotonic
    )

    started: float | None = None

    stage_started: float = field(
        default_factory=time.monotonic
    )

    transfer_current: int = 0
    transfer_total: int = 0

    tiles_done: int = 0
    tiles_total: int = 0
    tiles_elapsed: float = 0.0

    width: int = 0
    height: int = 0

    result: dict = field(
        default_factory=dict
    )

    error: str = ""

    delivered: bool = False
    terminal: bool = False

    last_edit: float = 0.0
    last_log: float = 0.0

    changed: asyncio.Event = field(
        default_factory=asyncio.Event
    )

    stop_updates: asyncio.Event = field(
        default_factory=asyncio.Event
    )

    @property
    def label(self) -> str:
        return MODE_LABELS.get(
            self.mode,
            self.mode,
        )

    @property
    def elapsed(self) -> float:
        return max(
            0.0,
            time.monotonic() - self.created,
        )

    @property
    def processing_elapsed(self) -> float:
        if self.started is None:
            return 0.0

        return max(
            0.0,
            time.monotonic() - self.started,
        )

    @property
    def stage_elapsed(self) -> float:
        return max(
            0.0,
            time.monotonic() - self.stage_started,
        )

    def set_stage(
        self,
        stage: str,
        percent: int | None = None,
    ) -> None:
        if self.terminal:
            return

        if stage != self.stage:
            previous = self.stage

            self.stage = stage
            self.stage_started = time.monotonic()

            self.transfer_current = 0
            self.transfer_total = 0

            log.info(
                "JOB_STAGE id=%s mode=%s "
                "from=%s to=%s elapsed=%.1fs",
                self.job_id,
                self.mode,
                previous,
                stage,
                self.elapsed,
            )

            self.changed.set()

        if percent is not None:
            self.percent = max(
                self.percent,
                min(99, int(percent)),
            )

    async def download_progress(
        self,
        current: int,
        total: int,
    ) -> None:
        if self.stage != "Downloading":
            return

        self.transfer_current = int(
            current
        )

        self.transfer_total = int(
            total or 0
        )

        if total:
            fraction = min(
                1.0,
                current / total,
            )

            self.percent = max(
                self.percent,
                1 + int(fraction * 11),
            )

    async def upload_progress(
        self,
        current: int,
        total: int,
    ) -> None:
        if self.stage != "Uploading":
            return

        self.transfer_current = int(
            current
        )

        self.transfer_total = int(
            total or 0
        )

        if total:
            fraction = min(
                1.0,
                current / total,
            )

            self.percent = max(
                self.percent,
                90 + int(fraction * 9),
            )

    def update_tiles(
        self,
        completed: int,
        total: int,
        elapsed: float,
    ) -> None:
        self.set_stage(
            "Enhancing",
            15,
        )

        self.tiles_done = max(
            0,
            int(completed),
        )

        self.tiles_total = max(
            0,
            int(total),
        )

        self.tiles_elapsed = max(
            0.0,
            float(elapsed),
        )

        if self.tiles_total > 0:
            fraction = min(
                1.0,
                self.tiles_done / self.tiles_total,
            )

            self.percent = max(
                self.percent,
                15 + int(fraction * 70),
            )

    def eta(self) -> float | None:
        expected = job_queue.expected_duration(
            self.mode
        )

        if self.stage == "Queued":
            wait = job_queue.estimated_wait(
                self.job_id
            )

            if wait is None or expected is None:
                return None

            return wait + expected

        if self.stage == "Uploading":
            if (
                self.transfer_total > 0
                and self.transfer_current > 0
                and self.stage_elapsed > 0.25
            ):
                remaining = (
                    self.transfer_total
                    - self.transfer_current
                )

                rate = (
                    self.transfer_current
                    / self.stage_elapsed
                )

                return max(
                    1.0,
                    remaining / max(rate, 1.0),
                )

        if (
            self.stage == "Enhancing"
            and self.tiles_done >= 2
            and self.tiles_total > self.tiles_done
            and self.tiles_elapsed > 0
        ):
            per_tile = (
                self.tiles_elapsed
                / self.tiles_done
            )

            remaining_tiles = (
                self.tiles_total
                - self.tiles_done
            )

            tile_eta = (
                per_tile * remaining_tiles
            )

            overhead = (
                max(3.0, expected * 0.08)
                if expected is not None
                else 5.0
            )

            return tile_eta + overhead

        if expected is not None:
            remaining = (
                expected - self.processing_elapsed
            )

            if remaining > 0:
                return remaining

        return None

    def render(self) -> str:
        icon = STAGE_ICONS.get(
            self.stage,
            "⚙️",
        )

        lines = [
            (
                f"{icon} <b>{escape(self.label)}"
                f" · {escape(self.stage)}</b>"
            ),
            "",
            (
                f"<code>{progress_bar(self.percent)}</code>"
                f" <b>{self.percent}%</b>"
            ),
            "",
        ]

        if self.stage == "Queued":
            position = job_queue.position(
                self.job_id
            )

            if position > 0:
                lines.extend(
                    [
                        (
                            "📋 Queue position: "
                            f"<b>{position} of "
                            f"{job_queue.pending}</b>"
                        ),
                        (
                            "👥 Waiting ahead: "
                            f"<b>{position - 1}</b>"
                        ),
                        (
                            "⚙️ Active workers: "
                            f"{job_queue.active}/"
                            f"{job_queue.workers}"
                        ),
                    ]
                )

            else:
                lines.append(
                    "📋 Queue: Preparing…"
                )

        else:
            lines.append(
                "📋 Queue: Running"
            )

        if self.stage in (
            "Downloading",
            "Uploading",
        ):
            if self.transfer_total > 0:
                lines.append(
                    "📦 "
                    f"{utils.format_bytes(self.transfer_current)}"
                    " / "
                    f"{utils.format_bytes(self.transfer_total)}"
                )

            if (
                self.transfer_current > 0
                and self.stage_elapsed >= 1.0
            ):
                speed = int(
                    self.transfer_current
                    / self.stage_elapsed
                )

                lines.append(
                    "🚀 Speed: "
                    f"{utils.format_bytes(speed)}/s"
                )

        if (
            self.stage == "Enhancing"
            and self.tiles_total > 0
        ):
            lines.append(
                "🧩 Tiles: "
                f"<b>{self.tiles_done} / "
                f"{self.tiles_total}</b>"
            )

        if self.width and self.height:
            lines.append(
                f"🖼 Original: {self.width} × "
                f"{self.height}"
            )

        eta = self.eta()

        eta_text = (
            f"~{duration(max(1, eta))}"
            if eta is not None
            else "Calculating…"
        )

        lines.extend(
            [
                f"⏱ Elapsed: <b>{duration(self.elapsed)}</b>",
                (
                    "⌛ Estimated remaining: "
                    f"<b>{eta_text}</b>"
                ),
                "",
                f"🆔 <code>{escape(self.job_id)}</code>",
            ]
        )

        return "\n".join(lines)

    def status_alert(self) -> str:
        position = job_queue.position(
            self.job_id
        )

        queue_text = (
            f"Queue: #{position}"
            if position > 0
            else "Queue: Running"
        )

        eta = self.eta()

        eta_text = (
            f"~{duration(eta)}"
            if eta is not None
            else "Calculating…"
        )

        tiles = ""

        if self.tiles_total:
            tiles = (
                f"\nTiles: {self.tiles_done}/"
                f"{self.tiles_total}"
            )

        return (
            f"{self.label} · {self.stage}\n"
            f"Progress: {self.percent}%\n"
            f"{queue_text}"
            f"{tiles}\n"
            f"Elapsed: {duration(self.elapsed)}\n"
            f"Remaining: {eta_text}"
        )

    def final_text(self) -> str:
        if self.delivered:
            width = self.result.get(
                "width",
                "?",
            )

            height = self.result.get(
                "height",
                "?",
            )

            size = int(
                self.result.get("size", 0)
            )

            return (
                f"✅ <b>{escape(self.label)} · Completed</b>\n\n"
                "<code>██████████</code> <b>100%</b>\n\n"
                f"🖼 Resolution: <b>{width} × {height}</b>\n"
                f"📦 File size: {utils.format_bytes(size)}\n"
                f"⏱ Total time: {duration(self.elapsed)}\n"
                "📤 Document delivered successfully.\n\n"
                f"🆔 <code>{escape(self.job_id)}</code>"
            )

        return (
            f"❌ <b>{escape(self.label)} · Failed</b>\n\n"
            f"{escape(self.error)}\n\n"
            f"📍 Stage: {escape(self.stage)}\n"
            f"⏱ Elapsed: {duration(self.elapsed)}\n\n"
            f"🆔 <code>{escape(self.job_id)}</code>"
        )


async def _progress_loop(
    job: LiveJob,
) -> None:
    """
    Periodically refresh the same Telegram message.

    Transfer callbacks only update memory; they do not make
    Telegram requests for every transferred chunk.
    """

    last_stage = None
    last_persist = 0.0

    while not job.stop_updates.is_set():
        try:
            now = time.monotonic()

            stage_changed = (
                job.stage != last_stage
            )

            minimum_delay = (
                1.5
                if stage_changed
                else PROGRESS_INTERVAL
            )

            if now - job.last_edit >= minimum_delay:
                text = job.render()

                await edit_message(
                    client=job.client,
                    chat_id=job.chat_id,
                    message_id=job.message_id,
                    text=text,
                    job_id=job.job_id,
                )

                job.last_edit = time.monotonic()

                last_stage = job.stage

            if (
                stage_changed
                or now - last_persist >= 15
            ):
                if not job.stop_updates.is_set():
                    try:
                        async with asyncio.timeout(
                            DB_TIMEOUT
                        ):
                            await db.jobs.update_one(
                                {
                                    "_id": job.job_id,
                                    "status": {
                                        "$in": [
                                            "queued",
                                            "processing",
                                        ]
                                    },
                                },
                                {
                                    "$set": {
                                        "stage": job.stage,
                                        "progress": job.percent,
                                        "tiles_done": job.tiles_done,
                                        "tiles_total": job.tiles_total,
                                        "elapsed": round(
                                            job.elapsed,
                                            2,
                                        ),
                                        "heartbeat_at": utcnow(),
                                        "updated_at": utcnow(),
                                    }
                                },
                            )

                    except Exception:
                        log.warning(
                            "JOB_HEARTBEAT_FAILED id=%s",
                            job.job_id,
                            exc_info=True,
                        )

                last_persist = time.monotonic()

            if now - job.last_log >= 15:
                eta = job.eta()

                log.info(
                    "JOB_PROGRESS id=%s mode=%s "
                    "stage=%s progress=%d%% "
                    "tiles=%d/%d queue=%d "
                    "elapsed=%.1fs eta=%s",
                    job.job_id,
                    job.mode,
                    job.stage,
                    job.percent,
                    job.tiles_done,
                    job.tiles_total,
                    job_queue.position(
                        job.job_id
                    ),
                    job.elapsed,
                    (
                        f"{eta:.1f}s"
                        if eta is not None
                        else "unknown"
                    ),
                )

                job.last_log = now

            job.changed.clear()

            try:
                await asyncio.wait_for(
                    job.changed.wait(),
                    timeout=1.0,
                )

            except asyncio.TimeoutError:
                pass

        except asyncio.CancelledError:
            raise

        except Exception:
            log.exception(
                "PROGRESS_LOOP_ERROR id=%s",
                job.job_id,
            )

            await asyncio.sleep(2)


async def _terminate_process(
    process: asyncio.subprocess.Process,
    job_id: str,
) -> None:
    if process.returncode is not None:
        return

    log.warning(
        "WORKER_TERMINATING id=%s pid=%s",
        job_id,
        process.pid,
    )

    with suppress(ProcessLookupError):
        process.terminate()

    try:
        await asyncio.wait_for(
            process.wait(),
            timeout=3,
        )

    except asyncio.TimeoutError:
        log.warning(
            "WORKER_KILLING id=%s pid=%s",
            job_id,
            process.pid,
        )

        with suppress(ProcessLookupError):
            process.kill()

        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=5,
            )

        except asyncio.TimeoutError:
            log.error(
                "WORKER_REAP_TIMEOUT id=%s pid=%s",
                job_id,
                process.pid,
            )

    log.info(
        "WORKER_STOPPED id=%s pid=%s returncode=%s",
        job_id,
        process.pid,
        process.returncode,
    )


async def _run_enhancer(
    job: LiveJob,
    input_path: str,
    output_path: str,
) -> dict:
    job.set_stage(
        "Validating",
        13,
    )

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-m",
        "core.progress_worker",
        input_path,
        output_path,
        job.mode,
        cwd=str(ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=None,
        limit=1024 * 1024,
    )

    log.info(
        "WORKER_CREATED id=%s pid=%s mode=%s",
        job.job_id,
        process.pid,
        job.mode,
    )

    result = None
    error = None

    try:
        if process.stdout is None:
            raise EnhanceError(
                "The processing worker could not be started."
            )

        while True:
            line = await process.stdout.readline()

            if not line:
                break

            try:
                event = json.loads(
                    line.decode(
                        "utf-8",
                        errors="replace",
                    )
                )

            except json.JSONDecodeError:
                log.debug(
                    "WORKER_OUTPUT id=%s output=%s",
                    job.job_id,
                    line[:500],
                )

                continue

            if not isinstance(event, dict):
                continue

            kind = event.get(
                "event"
            )

            if kind == "stage":
                stage = event.get(
                    "stage",
                    "",
                )

                milestones = {
                    "Validating": 13,
                    "Analyzing": 15,
                    "Enhancing": 15,
                    "Finalizing": 86,
                }

                if stage in milestones:
                    job.set_stage(
                        stage,
                        milestones[stage],
                    )

            elif kind == "source":
                job.width = int(
                    event.get("width", 0)
                )

                job.height = int(
                    event.get("height", 0)
                )

            elif kind == "tiles":
                job.update_tiles(
                    completed=int(
                        event.get("completed", 0)
                    ),
                    total=int(
                        event.get("total", 0)
                    ),
                    elapsed=float(
                        event.get("elapsed", 0)
                    ),
                )

            elif kind == "result":
                result = event

                job.set_stage(
                    "Finalizing",
                    89,
                )

            elif kind == "error":
                error = str(
                    event.get(
                        "message",
                        "Image enhancement failed.",
                    )
                )

        code = await process.wait()

        log.info(
            "WORKER_EXITED id=%s pid=%s code=%s",
            job.job_id,
            process.pid,
            code,
        )

        if code != 0:
            if error:
                raise EnhanceError(
                    error
                )

            if code in (-9, 137):
                raise EnhanceError(
                    "The processing worker was forcibly stopped. "
                    "The server may have run out of memory. "
                    "Try a smaller photograph or another mode."
                )

            raise EnhanceError(
                f"The processing worker stopped unexpectedly "
                f"(exit code {code}). Please try again."
            )

        if result is None:
            raise EnhanceError(
                "The worker finished without an image result."
            )

        if not os.path.isfile(
            output_path
        ):
            raise EnhanceError(
                "The enhanced file could not be found."
            )

        return result

    finally:
        if process.returncode is None:
            await _terminate_process(
                process,
                job.job_id,
            )


async def _process_image(
    job: LiveJob,
    input_path: str,
    output_path: str,
) -> None:
    job.set_stage(
        "Downloading",
        1,
    )

    downloaded = await job.client.download_media(
        job.file_id,
        file_name=input_path,
        progress=job.download_progress,
    )

    if (
        not downloaded
        or not os.path.isfile(input_path)
        or os.path.getsize(input_path) <= 0
    ):
        raise EnhanceError(
            "Telegram could not download the original image. "
            "Please upload it again."
        )

    log.info(
        "DOWNLOAD_FINISHED id=%s bytes=%d",
        job.job_id,
        os.path.getsize(input_path),
    )

    job.percent = max(
        job.percent,
        12,
    )

    job.result = await _run_enhancer(
        job,
        input_path,
        output_path,
    )

    job.set_stage(
        "Uploading",
        90,
    )

    size = os.path.getsize(
        output_path
    )

    job.result["size"] = size

    width = int(
        job.result["width"]
    )

    height = int(
        job.result["height"]
    )

    extension = Path(
        output_path
    ).suffix

    caption = (
        f"<b>{escape(job.label)}</b> · "
        f"{escape(job.result.get('type_label', 'Image'))}\n"
        f"🖼 {width} × {height} px\n"
        f"📦 {utils.format_bytes(size)}\n"
        f"⏱ Enhancement: "
        f"{duration(job.result.get('elapsed', 0))}"
    )

    note = job.result.get(
        "note",
        "",
    )

    if note:
        caption += (
            "\n\n<i>"
            f"{escape(str(note)[:350])}"
            "</i>"
        )

    caption += (
        "\n\n🆔 "
        f"<code>{escape(job.job_id)}</code>"
    )

    filename = (
        f"enhanced_{job.mode}_"
        f"{width}x{height}"
        f"{extension}"
    )

    document = await job.client.send_document(
        job.chat_id,
        output_path,
        caption=caption,
        file_name=filename,
        parse_mode=ParseMode.HTML,
        progress=job.upload_progress,
    )

    if document is None:
        raise EnhanceError(
            "Telegram did not confirm delivery of the "
            "enhanced document. Please try again."
        )

    job.delivered = True

    job.result["document_message_id"] = (
        document.id
    )

    job.percent = 100

    log.info(
        "DOCUMENT_DELIVERED id=%s "
        "message_id=%s bytes=%d",
        job.job_id,
        document.id,
        size,
    )


async def _send_preview(
    job: LiveJob,
    output_path: str,
) -> None:
    try:
        async with asyncio.timeout(
            PREVIEW_TIMEOUT
        ):
            await job.client.send_photo(
                job.chat_id,
                output_path,
                caption=(
                    "Preview only. Download the document "
                    "above for full quality."
                ),
            )

    except asyncio.CancelledError:
        raise

    except Exception:
        log.warning(
            "PREVIEW_FAILED id=%s "
            "document_already_delivered=true",
            job.job_id,
            exc_info=True,
        )


async def _finish_job(
    job: LiveJob,
    progress_task: asyncio.Task,
) -> None:
    """
    Stop progress edits before writing the final message.

    This prevents an older heartbeat from overwriting the
    success or failure notification.
    """

    job.terminal = True

    job.stop_updates.set()
    job.changed.set()

    progress_task.cancel()

    await asyncio.gather(
        progress_task,
        return_exceptions=True,
    )

    status = (
        "done"
        if job.delivered
        else "failed"
    )

    if not job.delivered and not job.error:
        job.error = (
            "The enhancement was interrupted. "
            "Please try again."
        )

    final_text = job.final_text()

    fields = {
        "status": status,
        "stage": (
            "Completed"
            if job.delivered
            else "Failed"
        ),
        "last_stage": job.stage,
        "progress": (
            100
            if job.delivered
            else job.percent
        ),
        "elapsed": round(
            job.elapsed,
            2,
        ),
        "processing_seconds": round(
            job.processing_elapsed,
            2,
        ),
        "finished_at": utcnow(),
        "error": (
            None
            if job.delivered
            else job.error[:500]
        ),
        "terminal_text": final_text,
        "terminal_notified": False,
        "progress_message_id": job.message_id,
    }

    if job.delivered:
        fields.update(
            {
                "width": job.result.get("width"),
                "height": job.result.get("height"),
                "engine": job.result.get("engine"),
                "image_type": job.result.get("image_type"),
                "output_bytes": job.result.get("size"),
                "document_message_id": job.result.get(
                    "document_message_id"
                ),
                "note": job.result.get("note", ""),
            }
        )

    saved = await persist(
        job.job_id,
        **fields,
    )

    if not saved:
        await asyncio.sleep(1)

        await persist(
            job.job_id,
            **fields,
        )

    notified = await deliver_terminal(
        client=job.client,
        chat_id=job.chat_id,
        message_id=job.message_id,
        job_id=job.job_id,
        text=final_text,
    )

    if notified:
        await persist(
            job.job_id,
            terminal_notified=True,
        )

    log.info(
        "JOB_FINISHED id=%s mode=%s "
        "status=%s stage=%s progress=%d "
        "elapsed=%.2fs notified=%s",
        job.job_id,
        job.mode,
        status,
        job.stage,
        job.percent,
        job.elapsed,
        notified,
    )


async def _supervise(
    job: LiveJob,
) -> None:
    input_path = None
    output_path = None

    progress_task = asyncio.create_task(
        _progress_loop(job),
        name=f"progress-{job.job_id}",
    )

    timeout = timeout_for_mode(
        job.mode
    )

    cancelled = False

    try:
        async with job_queue.slot(
            job.job_id,
            job.mode,
            queue_timeout=QUEUE_TIMEOUT,
        ):
            job.started = time.monotonic()

            job.set_stage(
                "Downloading",
                1,
            )

            async with asyncio.timeout(
                timeout
            ):
                await persist(
                    job.job_id,
                    status="processing",
                    stage="Downloading",
                    started_at=utcnow(),
                    heartbeat_at=utcnow(),
                    timeout_seconds=timeout,
                )

                input_path = utils.new_temp_path(
                    ".jpg"
                )

                output_path = utils.new_temp_path(
                    output_suffix(job.mode)
                )

                await _process_image(
                    job,
                    input_path,
                    output_path,
                )

            if job.delivered:
                job_queue.record_duration(
                    job.mode,
                    job.processing_elapsed,
                )

    except asyncio.TimeoutError:
        if job.started is None:
            job.error = (
                "The job waited in the queue for more than "
                f"{duration(QUEUE_TIMEOUT)}. "
                "The server is busy. Please try again later."
            )

        else:
            job.error = (
                f"The job exceeded its {duration(timeout)} "
                f"time limit during {job.stage.lower()}. "
                "Processing has been stopped. "
                "Please retry with a smaller photograph "
                "or another mode."
            )

        log.error(
            "JOB_TIMEOUT id=%s mode=%s "
            "stage=%s elapsed=%.1fs limit=%ds",
            job.job_id,
            job.mode,
            job.stage,
            job.elapsed,
            (
                QUEUE_TIMEOUT
                if job.started is None
                else timeout
            ),
        )

    except asyncio.CancelledError:
        cancelled = True

        job.error = (
            "The enhancement service restarted or stopped "
            "before this job finished. Please send the image again."
        )

        log.warning(
            "JOB_CANCELLED id=%s stage=%s",
            job.job_id,
            job.stage,
        )

    except (EnhanceError, ValueError) as exc:
        job.error = str(exc)[:500]

        log.warning(
            "JOB_FAILED id=%s stage=%s error=%s",
            job.job_id,
            job.stage,
            job.error,
        )

    except Exception:
        log.exception(
            "JOB_CRASHED id=%s mode=%s stage=%s",
            job.job_id,
            job.mode,
            job.stage,
        )

        if job.stage == "Uploading":
            job.error = (
                "The photograph was enhanced, but Telegram "
                "could not deliver the document. Please try again."
            )

        elif job.stage == "Downloading":
            job.error = (
                "The original photograph could not be downloaded. "
                "Please upload the image again."
            )

        else:
            job.error = (
                "An unexpected error occurred during "
                f"{job.stage.lower()}. Please try again."
            )

    finally:
        try:
            await _finish_job(
                job,
                progress_task,
            )

            if (
                job.delivered
                and output_path
                and os.path.isfile(output_path)
                and not cancelled
            ):
                await _send_preview(
                    job,
                    output_path,
                )

        except Exception:
            log.exception(
                "JOB_FINALIZATION_FAILED id=%s",
                job.job_id,
            )

        finally:
            LIVE_JOBS.pop(
                job.job_id,
                None,
            )

            utils.remove(input_path)
            utils.remove(output_path)

            if input_path:
                utils.remove(
                    input_path + ".temp"
                )

                utils.remove(
                    input_path + ".part"
                )

            if output_path:
                utils.remove(
                    output_path + ".part"
                )

            utils.gc_hint()

    if cancelled:
        raise asyncio.CancelledError


async def _handle_mode(
    client: Client,
    query: CallbackQuery,
    data: str,
) -> None:
    parts = data.split(":")

    if (
        len(parts) != 3
        or query.from_user is None
        or query.message is None
    ):
        await safe_answer(
            query,
            "This button is no longer valid.",
            True,
        )

        return

    _, job_id, mode = parts

    user = query.from_user

    if mode not in MODES:
        await safe_answer(
            query,
            "Unknown mode.",
            True,
        )

        return

    if (
        job_id in SUBMITTING
        or job_id in LIVE_JOBS
    ):
        await safe_answer(
            query,
            "This image is already being processed.",
            True,
        )

        return

    SUBMITTING.add(job_id)

    claimed = False

    try:
        record = await db.get_job(
            job_id
        )

        if not record:
            await safe_answer(
                query,
                "This job expired. Send the photograph again.",
                True,
            )

            return

        if (
            record.get("source") != "bot"
            or int(record.get("user_id", 0)) != user.id
            or int(record.get("chat_id", 0))
            != query.message.chat.id
        ):
            await safe_answer(
                query,
                "This is not your image.",
                True,
            )

            return

        if record.get("status") != "pending":
            await safe_answer(
                query,
                "This job has already been submitted.",
                True,
            )

            return

        if await db.is_banned(user.id):
            await safe_answer(
                query,
                "You are not allowed to use this bot.",
                True,
            )

            return

        if not await is_subscribed(
            client,
            user.id,
        ):
            await safe_answer(
                query,
                "Please join our channel first.",
                True,
            )

            link = await invite_link(
                client
            )

            if link:
                await query.message.reply_text(
                    "Please join our channel first:\n"
                    f"{link}",
                    disable_web_page_preview=True,
                )

            return

        if not job_queue.running:
            await safe_answer(
                query,
                "The enhancement service is unavailable.",
                True,
            )

            return

        # Atomic claim prevents simultaneous mode-button
        # presses from submitting the same job twice.
        now = utcnow()

        async with asyncio.timeout(DB_TIMEOUT):
            claimed_record = (
                await db.jobs.find_one_and_update(
                    {
                        "_id": job_id,
                        "user_id": user.id,
                        "source": "bot",
                        "status": "pending",
                    },
                    {
                        "$set": {
                            "status": "queued",
                            "mode": mode,
                            "stage": "Queued",
                            "progress": 0,
                            "queued_at": now,
                            "updated_at": now,
                            "heartbeat_at": now,
                            "original_message_id": record.get(
                                "message_id"
                            ),
                            # This is the actual bot-owned
                            # mode-selection message.
                            "message_id": query.message.id,
                            "progress_message_id": query.message.id,
                            "terminal_notified": False,
                        }
                    },
                )
            )

        if claimed_record is None:
            await safe_answer(
                query,
                "This job is already being processed.",
                True,
            )

            return

        claimed = True

        async with asyncio.timeout(DB_TIMEOUT):
            allowed, used = await db.consume_quota(
                user_key(user.id),
                settings.DAILY_LIMIT,
            )

        if not allowed:
            await persist(
                job_id,
                status="pending",
                stage="Pending",
                mode=None,
            )

            claimed = False

            await safe_answer(
                query,
                (
                    f"Daily limit reached "
                    f"({settings.DAILY_LIMIT}). "
                    "Come back tomorrow."
                ),
                True,
            )

            return

        job = LiveJob(
            client=client,
            job_id=job_id,
            user_id=user.id,
            chat_id=query.message.chat.id,
            message_id=query.message.id,
            mode=mode,
            file_id=record["file_id"],
        )

        LIVE_JOBS[job_id] = job

        job_queue.spawn(
            _supervise(job),
            name=f"telegram-job-{job_id}",
        )

        claimed = False

        log.info(
            "TELEGRAM_JOB_SUBMITTED id=%s "
            "mode=%s message_id=%s quota_used=%d",
            job_id,
            mode,
            query.message.id,
            used,
        )

        await safe_answer(
            query,
            "Enhancement queued.",
        )

    except Exception:
        log.exception(
            "TELEGRAM_SUBMISSION_FAILED id=%s",
            job_id,
        )

        if claimed:
            LIVE_JOBS.pop(
                job_id,
                None,
            )

            text = (
                "❌ <b>Could not start enhancement</b>\n\n"
                "The processing service could not accept "
                "this job. Please try again.\n\n"
                f"🆔 <code>{escape(job_id)}</code>"
            )

            await persist(
                job_id,
                status="failed",
                stage="Failed",
                error="Job submission failed.",
                terminal_text=text,
                terminal_notified=False,
                finished_at=utcnow(),
            )

            notified = await deliver_terminal(
                client,
                query.message.chat.id,
                query.message.id,
                job_id,
                text,
            )

            if notified:
                await persist(
                    job_id,
                    terminal_notified=True,
                )

        await safe_answer(
            query,
            "Unable to start the job. Please try again.",
            True,
        )

    finally:
        SUBMITTING.discard(job_id)


async def _handle_status_button(
    query: CallbackQuery,
    job_id: str,
) -> None:
    user = query.from_user

    if user is None:
        return

    job = LIVE_JOBS.get(
        job_id
    )

    if job is not None:
        if job.user_id != user.id:
            await safe_answer(
                query,
                "This is not your job.",
                True,
            )

            return

        if job.terminal:
            await safe_answer(
                query,
                (
                    "Completed."
                    if job.delivered
                    else "This job has failed."
                ),
                True,
            )

            return

        await safe_answer(
            query,
            job.status_alert(),
            True,
        )

        job.changed.set()

        return

    record = await db.get_job(
        job_id
    )

    if (
        not record
        or record.get("source") != "bot"
        or int(record.get("user_id", 0)) != user.id
    ):
        await safe_answer(
            query,
            "Job not found.",
            True,
        )

        return

    status = record.get(
        "status",
        "unknown",
    )

    if status == "done":
        text = (
            "✅ Completed\n"
            f"{record.get('width', '?')} × "
            f"{record.get('height', '?')}\n"
            f"Elapsed: {duration(record.get('elapsed', 0))}"
        )

    elif status == "failed":
        text = (
            "❌ Failed\n"
            f"{record.get('error') or 'Please try again.'}"
        )

    else:
        text = (
            f"Stage: {record.get('stage', status)}\n"
            f"Progress: {record.get('progress', 0)}%\n"
            "Waiting for a worker status update."
        )

    await safe_answer(
        query,
        text,
        True,
    )


@Client.on_message(
    filters.private
    & filters.command("status")
)
async def status_command(
    client: Client,
    message: Message,
) -> None:
    user = message.from_user

    if user is None:
        return

    args = message.command or []

    requested_id = (
        args[1].strip()
        if len(args) >= 2
        else None
    )

    try:
        if requested_id:
            live = LIVE_JOBS.get(
                requested_id
            )

            if (
                live is not None
                and live.user_id == user.id
            ):
                await message.reply_text(
                    (
                        live.final_text()
                        if live.terminal
                        else live.render()
                    ),
                    parse_mode=ParseMode.HTML,
                    reply_markup=(
                        None
                        if live.terminal
                        else status_keyboard(
                            live.job_id
                        )
                    ),
                )

                return

        else:
            active_jobs = [
                item
                for item in LIVE_JOBS.values()
                if (
                    item.user_id == user.id
                    and not item.terminal
                )
            ]

            if active_jobs:
                active_jobs.sort(
                    key=lambda item: item.created,
                    reverse=True,
                )

                if len(active_jobs) == 1:
                    live = active_jobs[0]

                    await message.reply_text(
                        live.render(),
                        parse_mode=ParseMode.HTML,
                        reply_markup=status_keyboard(
                            live.job_id
                        ),
                    )

                    return

                lines = [
                    "📋 <b>Your active jobs</b>",
                    "",
                ]

                buttons = []

                for item in active_jobs[:10]:
                    eta = item.eta()

                    eta_text = (
                        f"~{duration(eta)}"
                        if eta is not None
                        else "Calculating…"
                    )

                    lines.extend(
                        [
                            (
                                f"<b>{escape(item.label)}</b>"
                                f" · {escape(item.stage)}"
                                f" · {item.percent}%"
                            ),
                            (
                                f"⏱ {duration(item.elapsed)}"
                                f" · ⌛ {eta_text}"
                            ),
                            (
                                f"🆔 <code>"
                                f"{escape(item.job_id)}</code>"
                            ),
                            "",
                        ]
                    )

                    buttons.append(
                        [
                            InlineKeyboardButton(
                                (
                                    f"🔄 {item.label} · "
                                    f"{item.job_id[:8]}"
                                ),
                                callback_data=(
                                    f"status:{item.job_id}"
                                ),
                            )
                        ]
                    )

                await message.reply_text(
                    "\n".join(lines),
                    parse_mode=ParseMode.HTML,
                    reply_markup=InlineKeyboardMarkup(
                        buttons
                    ),
                )

                return

        query = {
            "source": "bot",
            "user_id": user.id,
        }

        if requested_id:
            query["_id"] = requested_id

        else:
            query["status"] = {
                "$in": [
                    "queued",
                    "processing",
                    "done",
                    "failed",
                ]
            }

        async with asyncio.timeout(DB_TIMEOUT):
            record = await db.jobs.find_one(
                query,
                sort=[
                    ("updated_at", -1),
                ],
            )

        if record is None:
            await message.reply_text(
                (
                    "Job not found."
                    if requested_id
                    else (
                        "You have no enhancement jobs yet.\n"
                        "Send a photograph to get started."
                    )
                )
            )

            return

        job_id = record["_id"]

        if record.get("terminal_text"):
            await message.reply_text(
                record["terminal_text"],
                parse_mode=ParseMode.HTML,
            )

            return

        stage = record.get(
            "stage",
            record.get("status", "Unknown"),
        )

        if record.get("status") == "done":
            stage = "Completed"

        elif record.get("status") == "failed":
            stage = "Failed"

        progress = (
            100
            if record.get("status") == "done"
            else int(record.get("progress", 0))
        )

        lines = [
            "📋 <b>Job status</b>",
            "",
            f"Mode: {escape(record.get('mode') or 'Pending')}",
            f"Stage: {escape(stage)}",
            f"Progress: {progress}%",
            f"Elapsed: {duration(record.get('elapsed', 0))}",
            f"🆔 <code>{escape(job_id)}</code>",
        ]

        if record.get("error"):
            lines.extend(
                [
                    "",
                    (
                        "Error: "
                        f"{escape(record['error'])}"
                    ),
                ]
            )

        if record.get("status") in (
            "queued",
            "processing",
        ):
            lines.extend(
                [
                    "",
                    (
                        "No live worker is currently reporting "
                        "this job. Recovery is being checked."
                    ),
                ]
            )

        await message.reply_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
        )

    except Exception:
        log.exception(
            "STATUS_COMMAND_FAILED"
        )

        await message.reply_text(
            "Unable to retrieve your job status right now. "
            "Please try again shortly."
        )


@Client.on_callback_query()
async def callback_handler(
    client: Client,
    query: CallbackQuery,
) -> None:
    data = query.data or ""

    if data == "help":
        await safe_answer(query)

        try:
            await query.message.edit_text(
                _help_text()
                + "\n\n"
                + "<b>Processing status</b>\n"
                + "/status — Check your current jobs\n"
                + "/status JOB_ID — Check a specific job",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )

        except Exception:
            log.warning(
                "HELP_MESSAGE_EDIT_FAILED",
                exc_info=True,
            )

        return

    if data.startswith("status:"):
        job_id = data.split(
            ":",
            1,
        )[1]

        await _handle_status_button(
            query,
            job_id,
        )

        return

    if data.startswith("job:"):
        await _handle_mode(
            client,
            query,
            data,
        )

        return

    await safe_answer(query)


async def recover_interrupted_jobs(
    client: Client,
    started_at: dt.datetime,
) -> None:
    """
    Mark jobs interrupted by a previous application instance
    as failed and retry undelivered terminal notifications.

    Designed for a single running application instance.
    """

    stale_before = utcnow() - dt.timedelta(
        seconds=120
    )

    query = {
        "source": "bot",
        "status": {
            "$in": [
                "queued",
                "processing",
            ]
        },
        "updated_at": {
            "$lt": min(
                started_at,
                stale_before,
            )
        },
    }

    cursor = db.jobs.find(
        query
    ).limit(100)

    async for record in cursor:
        job_id = record["_id"]

        if (
            job_id in LIVE_JOBS
            or job_queue.contains(job_id)
        ):
            continue

        mode = MODE_LABELS.get(
            record.get("mode"),
            "Enhancement",
        )

        reason = (
            "The enhancement service restarted before "
            "your previous job could finish. "
            "Please send the photograph again."
        )

        text = (
            f"❌ <b>{escape(mode)} · Interrupted</b>\n\n"
            f"{escape(reason)}\n\n"
            f"🆔 <code>{escape(job_id)}</code>"
        )

        updated = await db.jobs.update_one(
            {
                "_id": job_id,
                "status": record["status"],
                "updated_at": record["updated_at"],
            },
            {
                "$set": {
                    "status": "failed",
                    "stage": "Failed",
                    "error": reason,
                    "terminal_text": text,
                    "terminal_notified": False,
                    "updated_at": utcnow(),
                    "finished_at": utcnow(),
                }
            },
        )

        if updated.modified_count:
            log.warning(
                "INTERRUPTED_JOB_RECOVERED id=%s",
                job_id,
            )

    retry_before = utcnow() - dt.timedelta(
        seconds=30
    )

    pending_notifications = db.jobs.find(
        {
            "source": "bot",
            "status": {
                "$in": [
                    "done",
                    "failed",
                ]
            },
            "terminal_notified": False,
            "terminal_text": {
                "$exists": True,
            },
            "updated_at": {
                "$lt": retry_before,
            },
            "$or": [
                {
                    "notification_attempts": {
                        "$exists": False,
                    }
                },
                {
                    "notification_attempts": {
                        "$lt": 5,
                    }
                },
            ],
        }
    ).limit(20)

    async for record in pending_notifications:
        job_id = record["_id"]

        if job_id in LIVE_JOBS:
            continue

        chat_id = record.get(
            "chat_id"
        )

        message_id = record.get(
            "progress_message_id"
        )

        if not chat_id:
            continue

        notified = False

        if message_id:
            notified = await deliver_terminal(
                client=client,
                chat_id=int(chat_id),
                message_id=int(message_id),
                job_id=job_id,
                text=record["terminal_text"],
            )

        else:
            # Legacy records may only contain the user's
            # original photo message ID. Never delete or edit
            # that message during recovery.
            try:
                async with asyncio.timeout(
                    EDIT_TIMEOUT
                ):
                    await client.send_message(
                        int(chat_id),
                        record["terminal_text"],
                        parse_mode=ParseMode.HTML,
                    )

                notified = True

            except Exception:
                log.warning(
                    "LEGACY_NOTIFICATION_FAILED id=%s",
                    job_id,
                    exc_info=True,
                )

        await db.jobs.update_one(
            {
                "_id": job_id,
            },
            {
                "$set": {
                    "terminal_notified": notified,
                    "updated_at": utcnow(),
                },
                "$inc": {
                    "notification_attempts": 1,
                },
            },
        )

        log.info(
            "TERMINAL_NOTIFICATION_RETRY "
            "id=%s delivered=%s",
            job_id,
            notified,
        )
