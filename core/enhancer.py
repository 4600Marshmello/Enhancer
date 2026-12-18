"""Pipeline orchestrator: type detection + classic ops + optional local models."""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from typing import Optional

import cv2

from core import opencv as ops
from core import realesrgan, utils
from core.base import (
    MODES,
    Engine,
    EnhanceError,
    EnhanceResult,
)
from core.info import settings

log = logging.getLogger(__name__)

_engine: Optional["Pipeline"] = None

TYPE_PLAN: dict[str, dict] = {
    "portrait": dict(deblock=0.0, denoise=0.35, face=True, colour=True, strong=False,
                     sharpen=0.42, radius=1.1, protect=False),
    "jewellery": dict(deblock=0.0, denoise=0.25, face=False, colour=True, strong=True,
                      sharpen=0.50, radius=1.0, protect=True),
    "old": dict(deblock=0.4, denoise=0.85, face=True, colour=True, strong=True,
                sharpen=0.45, radius=1.2, protect=False),
    "compressed": dict(deblock=0.95, denoise=0.6, face=True, colour=True, strong=False,
                       sharpen=0.45, radius=1.1, protect=False),
    "lowlight": dict(deblock=0.2, denoise=1.0, face=False, colour=True, strong=True,
                     sharpen=0.38, radius=1.1, protect=False),
    "landscape": dict(deblock=0.0, denoise=0.2, face=False, colour=True, strong=False,
                      sharpen=0.55, radius=1.2, protect=False),
    "text": dict(deblock=0.0, denoise=0.0, face=False, colour=False, strong=False,
                 sharpen=0.30, radius=0.8, protect=False),
    "anime": dict(deblock=0.0, denoise=0.1, face=False, colour=False, strong=False,
                  sharpen=0.25, radius=0.9, protect=False),
}


class Pipeline(Engine):
    """Single entry point used by the bot and the website."""

    name = "pipeline"

    def __init__(self) -> None:
        self._neural_checked: Optional[bool] = None

    # --------------------------------------------------------- neural gate
    def _neural_ok(self) -> bool:
        if self._neural_checked is not None:
            return self._neural_checked

        if settings.ENGINE == "opencv":
            self._neural_checked = False
            return False

        available = realesrgan.torch_available()
        if not available:
            if settings.ENGINE == "realesrgan":
                log.error("ENGINE=realesrgan but torch/realesrgan are missing - using OpenCV")
            else:
                log.info("Neural stack not installed - Auto will use the OpenCV pipeline")
        self._neural_checked = available
        return available

    # -------------------------------------------------------------- public
    async def enhance(self, input_path: str, output_path: str, mode: str) -> EnhanceResult:
        if mode not in MODES:
            raise EnhanceError(f"Unknown mode: {mode}")
        return await asyncio.to_thread(self._run, input_path, output_path, mode)

    # ---------------------------------------------------------------- plan
    @staticmethod
    def _fit_pixel_budget(target: int, stats: dict, plan: dict) -> int:
        long_side = max(1, int(stats["long_side"]))
        pixels = max(1, int(stats["pixels"]))
        budget = int(settings.PROFILE["max_output_pixels"])
        if target <= long_side:
            return long_side
        estimate = pixels * (target / long_side) ** 2
        if estimate <= budget:
            return target
        new_target = max(long_side, int(long_side * (budget / pixels) ** 0.5))
        note = plan.get("note") or ""
        plan["note"] = (note + " " if note else "") + f"output limited to {new_target}px"
        return new_target

    def _plan(self, mode: str, image_type: str, stats: dict) -> dict:
        profile = settings.PROFILE
        cap = int(profile["max_long_side"])
        long_side = int(stats["long_side"])

        plan = dict(TYPE_PLAN.get(image_type, TYPE_PLAN["landscape"]))
        plan["target"] = long_side
        plan["note"] = ""
        plan["engine"] = "opencv"

        def default_target(factor: float, floor: int = 1024) -> int:
            want = max(int(round(long_side * factor)), floor)
            return max(long_side, min(want, cap))

        if long_side < 2560:
            plan["target"] = default_target(2.0)

        if mode == "colour":
            plan.update(deblock=0.0, denoise=0.0, face=False, colour=True, strong=True,
                        sharpen=0.22, radius=0.9, protect=False, target=long_side)
        elif mode == "denoise":
            plan.update(denoise=max(0.85, float(plan.get("denoise", 0.0))), face=False,
                        target=long_side, sharpen=0.35, radius=1.0)
        elif mode == "face":
            plan.update(face=True, denoise=max(0.30, float(plan.get("denoise", 0.0))),
                        colour=True, strong=False, target=default_target(2.0))
        elif mode in ("4k", "8k"):
            want = settings.LONG_SIDE_4K if mode == "4k" else settings.LONG_SIDE_8K
            target = max(long_side, min(want, cap))
            if target < want:
                plan["note"] = (
                    f"{mode.upper()} limited to {target}px by "
                    f"RESOURCE_PROFILE={settings.PROFILE_NAME}"
                )
            plan["target"] = target
        elif mode == "enhance":
            plan.update(face=False, target=default_target(2.0))

        if plan.get("face"):
            allowed_by_profile = bool(profile["face"])
            forced = settings.FACE_RESTORE == "on"
            blocked = settings.FACE_RESTORE == "off"
            if blocked or not self._neural_ok() or (not allowed_by_profile and not forced):
                plan["face"] = False
            elif stats.get("faces", 0) < 1 and mode != "face":
                plan["face"] = False

        plan["target"] = self._fit_pixel_budget(plan["target"], stats, plan)
        return plan

    # ------------------------------------------------------------ execution
    def _run(self, input_path: str, output_path: str, mode: str) -> EnhanceResult:
        started = time.perf_counter()
        image = ops.read_image(input_path)

        stats = ops.analyze(image)
        image_type = stats["type"]
        if mode == "face" and image_type in ("text", "anime"):
            image_type = "portrait"

        plan = self._plan(mode, image_type, stats)
        log.info(
            "job mode=%s type=%s target=%dpx denoise=%.2f face=%s colour=%s",
            mode, image_type, plan["target"], plan.get("denoise", 0.0),
            plan.get("face"), plan.get("colour"),
        )

        work = image
        try:
            if plan.get("deblock", 0) > 0:
                work = ops.deblock(work, plan["deblock"])
            if plan.get("denoise", 0) > 0:
                work = ops.denoise(work, plan["denoise"])
            if plan.get("colour"):
                work = ops.grade(work, strong=bool(plan.get("strong")))
            if plan.get("protect"):
                work = ops.local_contrast(work, 0.18)
                work = ops.protect_highlights(work, 0.30)

            if plan.get("face"):
                restored = self._restore_faces(work)
                if restored is not None:
                    blend = settings.FACE_BLEND
                    work = cv2.addWeighted(restored, blend, work, 1.0 - blend, 0)
                    plan["engine"] = (
                        "faces + upscale" if plan["engine"] != "opencv" else "faces"
                    )

            work = self._upscale(work, plan, image_type)

            if plan.get("sharpen", 0) > 0:
                work = ops.unsharp(
                    work, plan["sharpen"], plan["radius"], settings.SHARPEN_THRESHOLD
                )

            out_h, out_w = work.shape[:2]
            ops.write_image(output_path, work)
        finally:
            del image
            del work
            gc.collect()

        elapsed = time.perf_counter() - started
        return EnhanceResult(
            output_path=output_path,
            mode=mode,
            image_type=image_type,
            width=out_w,
            height=out_h,
            elapsed=elapsed,
            engine=plan.get("engine", "opencv"),
            note=plan.get("note", ""),
        )

    def _restore_faces(self, image):
        try:
            if max(image.shape[:2]) > settings.FACE_MAX_SIDE:
                small = ops.resize_long_side(image, settings.FACE_MAX_SIDE)
                restored = realesrgan.hub.restore_faces(small)
                if restored is None:
                    return None
                return cv2.resize(
                    restored,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            return realesrgan.hub.restore_faces(image)
        except Exception:  # noqa: BLE001
            log.exception("Face restoration step failed; continuing without it")
            return None

    def _upscale(self, image, plan: dict, image_type: str):
        target = int(plan["target"])
        current = max(image.shape[:2])
        if target <= current + 2:
            return image

        if not self._neural_ok():
            return ops.resize_long_side(image, target)

        # RAM guard: rough peak = target pixels * 3 channels * 6 copies
        need_mb = (target * target) * 3.0 * 6.0 / (1024 * 1024)
        available = utils.available_ram_mb()
        if available < need_mb:
            reduced = max(current, int(target * 0.6))
            note = plan.get("note") or ""
            plan["note"] = (note + " " if note else "") + (
                f"upscale reduced to {reduced}px (only {available:.0f} MB RAM free)"
            )
            log.warning(
                "Not enough RAM for %dpx (need ~%.0f MB, have %.0f MB); using %dpx",
                target, need_mb, available, reduced,
            )
            target = reduced
            if target <= current + 2:
                return image

        name = realesrgan.pick_upscaler(image_type)
        out = None
        try:
            out = realesrgan.hub.upscale(image, name, target)
            if out is not None:
                plan["engine"] = f"realesrgan ({name})"
        except EnhanceError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("Neural upscale failed; falling back to Lanczos")

        if out is None:
            out = ops.resize_long_side(image, target)
        elif max(out.shape[:2]) != target:
            out = ops.resize_long_side(out, target)
        return out


def get_engine() -> Pipeline:
    """Return the singleton pipeline (created once)."""
    global _engine
    if _engine is None:
        _engine = Pipeline()
        log.info("Pipeline ready: %s", settings.summary())
    return _engine
