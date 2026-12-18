"""FastAPI app factory, page routes, and Telegram Login endpoints."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from core import utils
from core.base import MODE_LABELS, MODES, TYPE_LABELS
from core.clients import get_bot, load_handlers, set_me
from core.database import db
from core.enhancer import get_engine
from core.info import settings
from core.queue import job_queue
from webapp import WEB_DIR, client_key, page_context, templates
from webapp.enhance import router as enhance_router

log = logging.getLogger(__name__)

pages = APIRouter()
auth = APIRouter()


# ---------------------------------------------------------------- pages
@pages.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    auth_state = request.query_params.get("auth", "")
    context = page_context(
        request,
        modes=MODES,
        labels=MODE_LABELS,
        auth_failed=auth_state == "failed",
        auth_ok=auth_state == "ok",
        engine=settings.ENGINE,
        profile=settings.PROFILE_NAME,
    )
    return templates.TemplateResponse(request, "index.html", context)


@pages.get("/result/{job_id}", response_class=HTMLResponse)
async def result_page(request: Request, job_id: str) -> HTMLResponse:
    job = await db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("user_key") != client_key(request):
        raise HTTPException(status_code=403, detail="This result belongs to someone else")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="This job is not finished yet")

    output_path = job.get("output_path")
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=410, detail="This result has expired")

    mode = job.get("mode", "auto")
    image_type = job.get("image_type", "")
    try:
        file_size = utils.format_bytes(os.path.getsize(output_path))
    except OSError:
        file_size = "unknown"

    context = page_context(
        request,
        job_id=job_id,
        mode=mode,
        mode_label=MODE_LABELS.get(mode, mode),
        type_label=TYPE_LABELS.get(image_type, image_type or "Auto"),
        resolution=f"{job.get('width', '?')} × {job.get('height', '?')} px",
        file_size=file_size,
        elapsed=job.get("elapsed"),
        engine=job.get("engine", ""),
        note=job.get("note", ""),
        has_original=bool(job.get("input_path") and os.path.exists(job["input_path"])),
    )
    return templates.TemplateResponse(request, "result.html", context)


# ----------------------------------------------------------------- auth
@auth.get("/auth/telegram")
async def telegram_auth(request: Request):
    data = dict(request.query_params)
    user_id = utils.verify_telegram_auth(data, settings.BOT_TOKEN)

    if user_id is None:
        log.info("Telegram login rejected")
        return RedirectResponse(url="/?auth=failed", status_code=303)

    request.session["user_id"] = user_id
    request.session["first_name"] = data.get("first_name") or data.get("username") or "User"
    request.session["username"] = data.get("username") or ""
    log.info("Telegram login ok for %s", user_id)
    return RedirectResponse(url="/?auth=ok", status_code=303)


@auth.get("/auth/logout")
async def logout(request: Request):
    request.session.pop("user_id", None)
    request.session.pop("first_name", None)
    request.session.pop("username", None)
    return RedirectResponse(url="/", status_code=303)


# -------------------------------------------------------------- lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Startup: %s", settings.summary())

    await db.connect()
    get_engine()
    await job_queue.start()

    bot = get_bot()
    if bot is not None:
        try:
            await bot.start()
            load_handlers(bot)
            me = bot.me or await bot.get_me()
            set_me(me)
            log.info("Telegram bot started as @%s", getattr(me, "username", "?"))
        except Exception:  # noqa: BLE001
            log.exception("Telegram bot failed to start; continuing with the website only")
            try:
                await bot.stop()
            except Exception:  # noqa: BLE001
                pass
            bot = None

    app.state.bot = bot

    try:
        yield
    finally:
        if bot is not None:
            try:
                await bot.stop()
                log.info("Telegram bot stopped")
            except Exception:  # noqa: BLE001
                log.exception("Error while stopping the bot")
        await job_queue.stop()
        await db.close()
        log.info("Shutdown complete")


# ---------------------------------------------------------- app factory
def create_app() -> FastAPI:
    app = FastAPI(
        title="Image Enhancer",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.SECRET_KEY,
        session_cookie="ie_session",
        max_age=7 * 24 * 3600,
        same_site="lax",
        https_only=bool(settings.BASE_URL.startswith("https://")),
    )
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
    app.include_router(pages)
    app.include_router(auth)
    app.include_router(enhance_router)

    @app.get("/health", tags=["meta"])
    async def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
