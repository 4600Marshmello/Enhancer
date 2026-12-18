"""External AI engine: Replicate (preferred) or Hugging Face Inference API."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import mimetypes
import os
import time
from pathlib import Path

import httpx
from PIL import Image

from core.base import MODES, Engine, EnhanceError
from core.info import settings

log = logging.getLogger(__name__)

REPLICATE_API = "https://api.replicate.com/v1"
REPLICATE_VERSION = os.getenv(
    "REPLICATE_MODEL_VERSION",
    "f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa",
)
HF_ENDPOINT = "https://api-inference.huggingface.co/models"
HF_MODEL = os.getenv("HF_MODEL", "caidas/swin2SR-classical-sr-x2-64")

POLL_TIMEOUT = 300
POLL_INTERVAL = 2.0
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def _scale_for_mode(mode: str) -> int:
    return 4 if mode == "upscale4x" else 2


class APIEngine(Engine):
    name = "api"

    def __init__(self) -> None:
        self._replicate_token = settings.REPLICATE_API_TOKEN
        self._hf_token = settings.HF_API_TOKEN
        if not self._replicate_token and not self._hf_token:
            log.error("ENGINE=api but neither REPLICATE_API_TOKEN nor HF_API_TOKEN is set")

    async def enhance(self, input_path: str, output_path: str, mode: str) -> str:
        if mode not in MODES:
            raise EnhanceError(f"Unknown mode: {mode}")

        if self._replicate_token:
            payload = await self._run_replicate(input_path, mode)
        elif self._hf_token:
            payload = await self._run_huggingface(input_path)
        else:
            raise EnhanceError(
                "The AI engine is not configured. Set REPLICATE_API_TOKEN or HF_API_TOKEN."
            )

        try:
            image = Image.open(io.BytesIO(payload))
            image.load()
            image.convert("RGB").save(output_path, format="PNG")
        except Exception as exc:  # noqa: BLE001
            raise EnhanceError("The AI service returned an invalid image.") from exc

        return output_path

    async def _run_replicate(self, input_path: str, mode: str) -> bytes:
        data = Path(input_path).read_bytes()
        if len(data) > MAX_UPLOAD_BYTES:
            raise EnhanceError(
                "This image is too large for the AI engine. Use the standard engine or a smaller image."
            )
        mime = mimetypes.guess_type(input_path)[0] or "image/png"
        data_uri = f"data:{mime};base64,{base64.b64encode(data).decode()}"

        headers = {
            "Authorization": f"Token {self._replicate_token}",
            "Content-Type": "application/json",
        }
        body = {
            "version": REPLICATE_VERSION,
            "input": {
                "image": data_uri,
                "scale": _scale_for_mode(mode),
                "face_enhance": mode == "face",
            },
        }

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
                response = await client.post(f"{REPLICATE_API}/predictions", json=body, headers=headers)
                if response.status_code >= 400:
                    raise EnhanceError(
                        f"The AI service rejected the request ({response.status_code})."
                    )
                prediction = response.json()
                prediction_id = prediction.get("id")
                if not prediction_id:
                    raise EnhanceError("The AI service returned an unexpected response.")

                deadline = time.monotonic() + POLL_TIMEOUT
                while True:
                    if time.monotonic() > deadline:
                        raise EnhanceError("The AI service took too long. Please try again.")
                    await asyncio.sleep(POLL_INTERVAL)
                    poll = await client.get(
                        f"{REPLICATE_API}/predictions/{prediction_id}", headers=headers
                    )
                    if poll.status_code >= 400:
                        raise EnhanceError("Could not read the AI job status.")
                    prediction = poll.json()
                    status = prediction.get("status")
                    if status == "succeeded":
                        break
                    if status in ("failed", "canceled"):
                        raise EnhanceError("The AI service could not process this image.")

                output = prediction.get("output")
                url = output[0] if isinstance(output, list) and output else output
                if not isinstance(url, str):
                    raise EnhanceError("The AI service returned no image.")

                download = await client.get(url)
                if download.status_code >= 400:
                    raise EnhanceError("Could not download the AI result.")
                return download.content
        except EnhanceError:
            raise
        except httpx.HTTPError as exc:
            log.exception("Replicate request failed")
            raise EnhanceError("The AI service is unreachable right now.") from exc

    async def _run_huggingface(self, input_path: str) -> bytes:
        data = Path(input_path).read_bytes()
        if len(data) > MAX_UPLOAD_BYTES:
            raise EnhanceError(
                "This image is too large for the AI engine. Use the standard engine or a smaller image."
            )
        headers = {"Authorization": f"Bearer {self._hf_token}"}
        try:
            async with httpx.AsyncClient(timeout=POLL_TIMEOUT) as client:
                response = await client.post(
                    f"{HF_ENDPOINT}/{HF_MODEL}", headers=headers, content=data
                )
                if response.status_code >= 400:
                    raise EnhanceError(
                        f"The AI service rejected the request ({response.status_code})."
                    )
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("image/"):
                    raise EnhanceError("The AI service did not return an image (it may be loading).")
                return response.content
        except EnhanceError:
            raise
        except httpx.HTTPError as exc:
            log.exception("Hugging Face request failed")
            raise EnhanceError("The AI service is unreachable right now.") from exc
