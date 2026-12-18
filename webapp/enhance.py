"""JSON API: upload, poll status, download the result."""

from __future__ import annotations

import functools
import logging
import mimetypes
import os
import secrets

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from core import utils
from core.base import MODES, EnhanceError
from core.database import db
from core.enhancer import get_engine
from core.info import settings
from core.queue import job_queue
from webapp import client_key

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["api"])

UPLOAD_CHUNK = 1 << 20


async def _store_upload(upload: UploadFile, path: str) -> int:
    total = 0
    try:
        with open(path, "wb") as handle:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > settings.MAX_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"The image is too large. Maximum is "
                            f"{settings.MAX_IMAGE_MB} MB."
                        ),
                    )
                handle.write(chunk)
    finally:
        await upload.close()
    return total


@router.post("/enhance")
async def enhance(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("auto"),
) -> dict:
    if mode not in MODES:
        raise HTTPException(status_code=400, detail="Unknown mode")

    key = client_key(request)

    if key.startswith("tg:"):
        user_id = int(key.split(":", 1)[1])
        if await db.is_banned(user_id):
            raise HTTPException(
                status_code=403, detail="You are not allowed to use this service."
            )

    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
        suffix = ".png"

    allowed, used = await db.consume_quota(key, settings.DAILY_LIMIT)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily limit of {settings.DAILY_LIMIT} images reached. "
                "Try again tomorrow."
            ),
        )

    input_path = utils.new_temp_path(suffix)
    output_path = utils.new_temp_path(".png")

    try:
        size = await _store_upload(file, input_path)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        utils.validate_image(input_path, settings.MAX_IMAGE_BYTES, settings.MAX_IMAGE_PIXELS)
    except HTTPException:
        utils.remove(input_path)
        raise
    except ValueError as exc:
        utils.remove(input_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        utils.remove(input_path)
        log.exception("Upload failed")
        raise HTTPException(status_code=500, detail="The upload could not be stored.") from exc

    job_id = secrets.token_hex(8)
    await db.create_job(
        {
            "_id": job_id,
            "user_key": key,
            "source": "web",
            "status": "queued",
            "mode": mode,
            "input_path": input_path,
            "output_path": output_path,
        }
    )

    await job_queue.submit(
        job_id, functools.partial(_run_web_job, job_id, input_path, output_path, mode)
    )

    log.info("Web job %s queued for %s (mode=%s, %s bytes)", job_id, key, mode, size)
    return {
        "job_id": job_id,
        "status": "queued",
        "remaining": max(0, settings.DAILY_LIMIT - used),
    }


async def _run_web_job(job_id: str, input_path: str, output_path: str, mode: str) -> None:
    try:
        await db.update_job(job_id, status="processing")
        result = await get_engine().enhance(input_path, output_path, mode)
        await db.update_job(
            job_id,
            status="done",
            image_type=result.image_type,
            width=result.width,
            height=result.height,
            elapsed=round(result.elapsed, 2),
            engine=result.engine,
            note=result.note,
        )
        utils.schedule_cleanup([input_path, output_path], settings.RESULT_TTL_MINUTES * 60)
        log.info("Web job %s done (%s, %.1fs)", job_id, result.image_type, result.elapsed)
    except EnhanceError as exc:
        log.warning("Web job %s failed: %s", job_id, exc)
        await db.update_job(job_id, status="failed", error=str(exc)[:500])
        utils.remove(input_path)
        utils.remove(output_path)
    except Exception as exc:  # noqa: BLE001
        log.exception("Web job %s crashed", job_id)
        await db.update_job(job_id, status="failed", error=str(exc)[:500])
        utils.remove(input_path)
        utils.remove(output_path)


@router.get("/status/{job_id}")
async def status(request: Request, job_id: str) -> dict:
    job = await db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("user_key") != client_key(request):
        raise HTTPException(status_code=403, detail="This job belongs to someone else")

    payload = {
        "job_id": job_id,
        "status": job.get("status", "queued"),
        "mode": job.get("mode"),
        "image_type": job.get("image_type"),
        "width": job.get("width"),
        "height": job.get("height"),
        "elapsed": job.get("elapsed"),
        "note": job.get("note"),
        "error": job.get("error"),
    }
    if job.get("status") == "done":
        payload["result_url"] = f"/api/result/{job_id}"
        payload["page_url"] = f"/result/{job_id}"
    return payload


@router.get("/result/{job_id}")
async def result_file(request: Request, job_id: str) -> FileResponse:
    job = await db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("user_key") != client_key(request):
        raise HTTPException(status_code=403, detail="This result belongs to someone else")

    original = request.query_params.get("original", "") in ("1", "true", "yes")
    path = job.get("input_path") if original else job.get("output_path")

    if not path or not os.path.exists(path):
        raise HTTPException(status_code=410, detail="This result has expired")

    media_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    filename = "original" + os.path.splitext(path)[1] if original else "enhanced.png"
    return FileResponse(path, media_type=media_type, filename=filename)
