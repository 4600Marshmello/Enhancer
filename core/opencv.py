"""Classic OpenCV engine: analysis, type detection, colour grading, resize, sharpen.

Every routine here is CPU only and sized so it survives on a 512 MB instance.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

from core.base import EnhanceError
from core.info import settings

log = logging.getLogger(__name__)

MAX_COLOUR_ANALYSIS_SIDE = 512
DENOISE_NLM_MAX_PIXELS = 1_500_000
DENOISE_MAX_PIXELS = 8_000_000

_FACE_CASCADE = None


# --------------------------------------------------------------- image I/O
def read_image(path: str) -> np.ndarray:
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise EnhanceError("The uploaded file could not be read.") from exc
    if raw.size == 0:
        raise EnhanceError("The uploaded file is empty.")
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise EnhanceError("Unsupported or corrupted image file.")
    return image


def write_image(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), 95]
    else:
        ext, params = ".png", [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise EnhanceError("The result image could not be encoded.")
    try:
        buf.tofile(path)
    except OSError as exc:
        raise EnhanceError("The result image could not be saved.") from exc


# ---------------------------------------------------------------- analysis
def _cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier(path)
            _FACE_CASCADE = None if cascade.empty() else cascade
        except Exception:  # noqa: BLE001
            log.warning("Haar cascade unavailable; face detection disabled")
            _FACE_CASCADE = None
    return _FACE_CASCADE


def detect_faces(gray: np.ndarray) -> int:
    cascade = _cascade()
    if cascade is None:
        return 0
    height, width = gray.shape[:2]
    scale = 480.0 / max(height, width)
    small = (
        cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))))
        if scale < 1.0
        else gray
    )
    try:
        faces = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(28, 28))
    except Exception:  # noqa: BLE001
        return 0
    return int(len(faces))


def _blockiness(gray: np.ndarray) -> float:
    crop = gray[:1024, :1024].astype(np.int16)
    if crop.shape[1] < 32:
        return 0.0
    diff = np.abs(np.diff(crop, axis=1)).astype(np.float32)
    cols = np.arange(diff.shape[1])
    boundary = diff[:, (cols % 8) == 7]
    interior = diff[:, (cols % 8) != 7]
    if boundary.size == 0 or interior.size == 0:
        return 0.0
    return float(boundary.mean() / (interior.mean() + 1e-6))


def analyze(image: np.ndarray) -> dict:
    """Collect cheap statistics and classify the image type."""
    height, width = image.shape[:2]
    long_side = max(height, width)
    pixels = height * width

    full_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = MAX_COLOUR_ANALYSIS_SIDE / long_side
    if scale < 1.0:
        small = cv2.resize(
            image, (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1]
    edges = cv2.Canny(gray, 60, 160)
    median = cv2.medianBlur(gray, 3)

    quantised = (small // 32).reshape(-1, 3)
    colour_count = int(np.unique(quantised, axis=0).shape[0])

    hue = hsv[..., 0]
    warm_mask = (hue >= 8) & (hue <= 40) & (saturation > 70) & (hsv[..., 2] > 60)

    stats = {
        "width": width,
        "height": height,
        "long_side": long_side,
        "pixels": pixels,
        "luma_mean": float(gray.mean()),
        "luma_std": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "noise": float(np.mean(np.abs(gray.astype(np.float32) - median.astype(np.float32)))),
        "edge_density": float((edges > 0).mean()),
        "sat_mean": float(saturation.mean()),
        "colour_count": colour_count,
        "blockiness": _blockiness(full_gray),
        "specular": float((gray > 235).mean()),
        "warm": float(warm_mask.mean()),
        "faces": detect_faces(gray),
    }
    stats["type"] = classify(stats)
    log.info(
        "analysis: %dx%d type=%s faces=%d noise=%.2f sharp=%.0f block=%.2f colours=%d",
        width, height, stats["type"], stats["faces"], stats["noise"],
        stats["sharpness"], stats["blockiness"], colour_count,
    )
    return stats


def classify(stats: dict) -> str:
    """Heuristic image type detection. Order matters: specific checks first."""
    if (
        stats["colour_count"] < 900
        and stats["sat_mean"] < 70
        and stats["edge_density"] > 0.02
        and stats["sharpness"] > 180
    ):
        return "text"
    if (
        stats["colour_count"] < 4500
        and stats["noise"] < 2.5
        and stats["edge_density"] < 0.09
        and stats["sat_mean"] > 60
    ):
        return "anime"
    if stats["blockiness"] > 2.0 and stats["noise"] > 3.0:
        return "compressed"
    if stats["luma_mean"] < 72 and stats["noise"] > 4.0:
        return "lowlight"
    if stats["long_side"] < 900 or (stats["sharpness"] < 110 and stats["sat_mean"] < 55):
        return "old"
    if stats["faces"] >= 1:
        return "portrait"
    if (
        stats["specular"] > 0.012
        and stats["warm"] > 0.30
        and stats["edge_density"] > 0.07
    ):
        return "jewellery"
    return "landscape"


# ------------------------------------------------------------- colour work
def auto_white_balance(image: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return image
    channels = cv2.split(image.astype(np.float32))
    means = np.array([c.mean() for c in channels], dtype=np.float32) + 1e-6
    target = float(means.mean())
    gains = np.clip(target / means, 0.92, 1.08)          # never fight warm tones
    gains = 1.0 + (gains - 1.0) * float(strength)
    out = [np.clip(c * g, 0, 255) for c, g in zip(channels, gains)]
    return cv2.merge(out).astype(np.uint8)


def auto_levels(image: np.ndarray, clip_percent: float) -> np.ndarray:
    if clip_percent <= 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = lab[..., 0]
    low = float(np.percentile(light, clip_percent))
    high = float(np.percentile(light, 100.0 - clip_percent))
    if high - low < 8:
        return image
    scaled = (light.astype(np.float32) - low) * (255.0 / (high - low))
    lab[..., 0] = np.clip(scaled, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe_l(image: np.ndarray, clip: float) -> np.ndarray:
    if clip <= 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light, a_ch, b_ch = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def tone_curve(image: np.ndarray, shadow_lift: float, highlight_recovery: float) -> np.ndarray:
    if shadow_lift <= 0 and highlight_recovery <= 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    x = lab[..., 0].astype(np.float32) / 255.0
    if shadow_lift > 0:
        x = np.power(x, 1.0 / (1.0 + float(shadow_lift)))
    if highlight_recovery > 0:
        head = np.clip((x - 0.70) / 0.30, 0.0, 1.0)
        x = x - float(highlight_recovery) * head * head * (x - 0.70)
    lab[..., 0] = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def skin_mask(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    mask = cv2.GaussianBlur(mask, (0, 0), 3.0)
    return (mask.astype(np.float32) / 255.0)[..., None]


def vibrance(image: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    boost = amount * (1.0 - sat)
    boost = boost * (1.0 - 0.6 * skin_mask(image)[..., 0])   # protect skin
    hsv[..., 1] = np.clip(sat + boost, 0.0, 1.0) * 255.0
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def adjust_saturation(image: np.ndarray, amount: float) -> np.ndarray:
    if abs(amount) < 1e-3:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + amount), 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def protect_highlights(image: np.ndarray, amount: float, knee: int = 242) -> np.ndarray:
    if amount <= 0:
        return image
    data = image.astype(np.float32)
    over = np.clip(data - knee, 0.0, None)
    data = data - over * float(amount)
    return np.clip(data, 0, 255).astype(np.uint8)


def local_contrast(image: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return image
    sigma = max(3.0, min(image.shape[:2]) / 200.0)
    base = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(image, 1.0 + amount, base, -amount, 0)


def grade(image: np.ndarray, strong: bool = False) -> np.ndarray:
    """Natural colour grade. Warm tones stay warm, skin keeps its texture."""
    factor = 1.25 if strong else 1.0
    out = image
    out = auto_white_balance(out, min(1.0, settings.COLOUR_WHITE_BALANCE * factor))
    out = auto_levels(out, max(0.2, settings.COLOUR_LEVELS * (0.8 if strong else 1.0)))
    out = clahe_l(out, settings.COLOUR_CLAHE * (1.1 if strong else 1.0))
    out = tone_curve(
        out,
        settings.COLOUR_SHADOW_LIFT * factor,
        settings.COLOUR_HIGHLIGHT_RECOVERY * factor,
    )
    out = vibrance(out, min(0.45, settings.COLOUR_VIBRANCE * factor))
    out = adjust_saturation(out, min(0.15, settings.COLOUR_SATURATION * factor))
    return out


# ---------------------------------------------------------- denoise / misc
def denoise(image: np.ndarray, strength: float) -> np.ndarray:
    """``strength`` is 0..1. Cheap on big images, careful on small ones."""
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0:
        return image
    height, width = image.shape[:2]
    pixels = height * width

    if pixels <= DENOISE_NLM_MAX_PIXELS:
        h_value = max(1, int(round(settings.DENOISE_STRENGTH * strength)))
        return cv2.fastNlMeansDenoisingColored(image, None, h_value, h_value, 7, 21)

    if pixels > DENOISE_MAX_PIXELS:
        ratio = (DENOISE_MAX_PIXELS / pixels) ** 0.5
        small = cv2.resize(
            image, (max(1, int(width * ratio)), max(1, int(height * ratio))),
            interpolation=cv2.INTER_AREA,
        )
        h_value = max(1, int(round(settings.DENOISE_STRENGTH * strength)))
        small = cv2.fastNlMeansDenoisingColored(small, None, h_value, h_value, 7, 21)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)

    sigma = 18.0 + 30.0 * strength
    return cv2.bilateralFilter(image, 7, sigma, 7)


def deblock(image: np.ndarray, amount: float) -> np.ndarray:
    """Remove JPEG blocking while keeping real edges."""
    amount = max(0.0, min(1.0, float(amount)))
    if amount <= 0:
        return image
    smooth = cv2.bilateralFilter(image, 9, 45, 9)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    flat = (cv2.GaussianBlur(detail, (0, 0), 3.0) < 6.0).astype(np.float32)[..., None] * amount
    blended = image.astype(np.float32) * (1.0 - flat) + smooth.astype(np.float32) * flat
    return np.clip(blended, 0, 255).astype(np.uint8)


def unsharp(
    image: np.ndarray,
    amount: float,
    radius: float,
    threshold: float = 0.0,
) -> np.ndarray:
    if amount <= 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=max(0.3, float(radius)))
    detail = image.astype(np.float32) - blurred.astype(np.float32)
    if threshold > 0:
        detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
    out = image.astype(np.float32) + float(amount) * detail
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------- resizing
def resize_long_side(image: np.ndarray, target_long: int) -> np.ndarray:
    height, width = image.shape[:2]
    current = max(height, width)
    if target_long <= 0 or abs(target_long - current) <= 1:
        return image
    scale = float(target_long) / float(current)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def edge_preserving_resize(image: np.ndarray, target_long: int) -> np.ndarray:
    """For text/graphics: Lanczos keeps glyph edges cleaner than bicubic."""
    return resize_long_side(image, target_long)
