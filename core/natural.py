"""
Natural Detail Enhancement.

CPU-based photographic enhancement with:

- Adaptive noise estimation
- Skin texture protection
- Face and eye detection
- Selective highlight enhancement
- Multi-scale luminance sharpening
- Local anti-halo limiting
- Conservative portrait background softening
- Overlapping tiled processing
- Original-resolution preservation

Requires only the repository's existing OpenCV and NumPy packages.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from core.info import settings


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Processing configuration
# ---------------------------------------------------------------------------

ANALYSIS_SIDE = 768

TILE_SIZE_LOW = 384
TILE_SIZE_MEDIUM = 640
TILE_SIZE_HIGH = 896

TILE_OVERLAP = 32

FACE_CASCADE_NAME = "haarcascade_frontalface_default.xml"
EYE_CASCADE_NAME = "haarcascade_eye_tree_eyeglasses.xml"

_thread_local = threading.local()


@dataclass
class Analysis:
    image_type: str
    width: int
    height: int
    noise: float
    brightness: float
    contrast: float
    sharpness: float
    saturation: float
    blockiness: float
    faces: list
    eyes: list
    analysis_width: int
    analysis_height: int
    background: np.ndarray | None


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _clip01(value):
    return np.clip(value, 0.0, 1.0)


def _smoothstep(low: float, high: float, value):
    x = _clip01((value - low) / max(high - low, 1e-6))
    return x * x * (3.0 - 2.0 * x)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def _uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _tile_size() -> int:
    if settings.PROFILE_NAME == "low":
        return TILE_SIZE_LOW

    if settings.PROFILE_NAME == "high":
        return TILE_SIZE_HIGH

    return TILE_SIZE_MEDIUM


def _small_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]

    scale = min(1.0, ANALYSIS_SIDE / max(height, width))

    if scale >= 1.0:
        return image.copy()

    return cv2.resize(
        image,
        (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )


# ---------------------------------------------------------------------------
# Face and eye detection
# ---------------------------------------------------------------------------

def _cascade(filename: str):
    cache = getattr(_thread_local, "cascades", None)

    if cache is None:
        cache = {}
        _thread_local.cascades = cache

    if filename in cache:
        return cache[filename]

    try:
        path = os.path.join(cv2.data.haarcascades, filename)
        detector = cv2.CascadeClassifier(path)

        if detector.empty():
            detector = None

    except (AttributeError, cv2.error, OSError):
        log.warning("Unable to load cascade: %s", filename)
        detector = None

    cache[filename] = detector

    return detector


def _detect_faces(gray: np.ndarray) -> list:
    detector = _cascade(FACE_CASCADE_NAME)

    if detector is None or min(gray.shape[:2]) < 30:
        return []

    try:
        normalized = cv2.equalizeHist(gray)

        faces = detector.detectMultiScale(
            normalized,
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=(30, 30),
        )

        result = [
            tuple(int(v) for v in face)
            for face in faces
        ]

        result.sort(
            key=lambda item: item[2] * item[3],
            reverse=True,
        )

        return result[:20]

    except cv2.error:
        log.warning("Face detection failed")
        return []


def _detect_eyes(gray: np.ndarray, faces: list) -> list:
    detector = _cascade(EYE_CASCADE_NAME)

    if detector is None:
        return []

    eyes = []

    for x, y, width, height in faces:
        if width < 40 or height < 40:
            continue

        top = y + int(height * 0.15)
        bottom = y + int(height * 0.62)

        roi = gray[top:bottom, x:x + width]

        if roi.size == 0:
            continue

        try:
            found = detector.detectMultiScale(
                roi,
                scaleFactor=1.08,
                minNeighbors=5,
                minSize=(
                    max(8, int(width * 0.10)),
                    max(8, int(height * 0.08)),
                ),
            )

        except cv2.error:
            continue

        candidates = []

        for ex, ey, ew, eh in found:
            if ew > width * 0.48:
                continue

            if eh > height * 0.36:
                continue

            candidates.append(
                (
                    int(x + ex),
                    int(top + ey),
                    int(ew),
                    int(eh),
                )
            )

        candidates.sort(
            key=lambda item: item[2] * item[3],
            reverse=True,
        )

        selected = []

        for candidate in candidates:
            cx = candidate[0] + candidate[2] * 0.5

            if any(
                abs(cx - (other[0] + other[2] * 0.5))
                < width * 0.18
                for other in selected
            ):
                continue

            selected.append(candidate)

            if len(selected) == 2:
                break

        eyes.extend(selected)

    return eyes


# ---------------------------------------------------------------------------
# Image statistics
# ---------------------------------------------------------------------------

def _estimate_noise(image: np.ndarray) -> float:
    """
    Estimate original-resolution noise from relatively flat areas.

    Sampling avoids treating a downscaled preview as the original noise level.
    """

    height, width = image.shape[:2]

    sample_size = 192

    estimates = []

    for fy in (0.20, 0.50, 0.80):
        for fx in (0.20, 0.50, 0.80):
            x = max(
                0,
                min(
                    width - sample_size,
                    int(width * fx) - sample_size // 2,
                ),
            )

            y = max(
                0,
                min(
                    height - sample_size,
                    int(height * fy) - sample_size // 2,
                ),
            )

            patch = image[
                y:y + sample_size,
                x:x + sample_size,
            ]

            if min(patch.shape[:2]) < 8:
                continue

            gray = cv2.cvtColor(
                patch,
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)

            base = _blur(gray, 1.4)

            gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)

            magnitude = cv2.magnitude(gx, gy)

            threshold = float(np.percentile(magnitude, 35))

            flat = magnitude <= max(3.0, threshold)

            laplacian = cv2.Laplacian(gray, cv2.CV_32F)

            values = laplacian[flat]

            if values.size < 64:
                continue

            median = np.median(values)

            deviation = float(
                np.median(np.abs(values - median))
            )

            sigma = deviation / (0.67448975 * np.sqrt(20.0))

            estimates.append(float(sigma))

    if not estimates:
        return 0.0

    return float(
        np.clip(np.percentile(estimates, 40), 0.0, 30.0)
    )


def _blockiness(image: np.ndarray) -> float:
    patch = image[:1024, :1024]

    if min(patch.shape[:2]) < 32:
        return 1.0

    gray = cv2.cvtColor(
        patch,
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float32)

    scores = []

    for axis in (0, 1):
        differences = np.abs(np.diff(gray, axis=axis))

        if axis == 0:
            differences = differences.T

        indices = np.arange(differences.shape[1])

        boundaries = differences[:, indices % 8 == 7]
        interior = differences[:, indices % 8 != 7]

        if boundaries.size and interior.size:
            scores.append(
                float(
                    (boundaries.mean() + 0.5)
                    / (interior.mean() + 0.5)
                )
            )

    return float(np.mean(scores)) if scores else 1.0


def _classify(
    gray: np.ndarray,
    small: np.ndarray,
    faces: list,
    noise: float,
    brightness: float,
    sharpness: float,
    saturation: float,
    blockiness: float,
    original_long_side: int,
) -> str:
    if faces:
        return "portrait"

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    edges = cv2.Canny(gray, 70, 160)
    edge_density = float(np.mean(edges > 0))

    # Sample a bounded number of pixels.
    step = max(1, int(np.sqrt(gray.size / 100000)))

    sample = small[::step, ::step]

    # 32 levels per channel, up to 32768 distinct bins.
    quantized = (
        sample.astype(np.int32) // 8
    )

    packed = (
        quantized[..., 0]
        + quantized[..., 1] * 32
        + quantized[..., 2] * 1024
    )

    colour_count = int(np.unique(packed).size)

    extreme_ratio = float(
        np.mean((gray < 25) | (gray > 230))
    )

    if (
        colour_count < 180
        and saturation < 45
        and edge_density > 0.025
        and extreme_ratio > 0.50
        and sharpness > 170
    ):
        return "text"

    if (
        colour_count < 350
        and saturation > 65
        and noise < 1.4
        and edge_density < 0.15
    ):
        return "anime"

    warm = (
        (hsv[..., 0] >= 5)
        & (hsv[..., 0] <= 38)
        & (hsv[..., 1] > 55)
        & (hsv[..., 2] > 70)
    )

    highlights = float(np.mean(gray > 225))

    if (
        highlights > 0.008
        and float(np.mean(warm)) > 0.16
        and edge_density > 0.055
    ):
        return "jewellery"

    if brightness < 72 and noise > 2.0:
        return "lowlight"

    if blockiness > 1.65:
        return "compressed"

    if (
        original_long_side < 800
        and sharpness < 130
    ):
        return "old"

    return "landscape"


# ---------------------------------------------------------------------------
# Portrait background estimation
# ---------------------------------------------------------------------------

def _background_mask(
    small: np.ndarray,
    faces: list,
) -> np.ndarray | None:
    """
    Conservative foreground estimation using face-seeded GrabCut.

    Skip uncertain cases instead of applying artificial blur everywhere.
    """

    if not faces or len(faces) > 4:
        return None

    height, width = small.shape[:2]

    if min(height, width) < 100:
        return None

    largest = max(face[2] for face in faces)

    if largest < min(height, width) * 0.10:
        return None

    if largest > min(height, width) * 0.85:
        return None

    labels = np.full(
        (height, width),
        cv2.GC_PR_BGD,
        dtype=np.uint8,
    )

    border = max(2, min(height, width) // 100)

    labels[:border, :] = cv2.GC_BGD
    labels[-border:, :] = cv2.GC_BGD
    labels[:, :border] = cv2.GC_BGD
    labels[:, -border:] = cv2.GC_BGD

    protection = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    for x, y, fw, fh in faces:
        cx = x + fw // 2
        cy = y + fh // 2

        # Head and hair.
        cv2.ellipse(
            labels,
            (cx, cy - int(fh * 0.10)),
            (max(1, int(fw * 0.82)), max(1, int(fh * 1.04))),
            0,
            0,
            360,
            cv2.GC_PR_FGD,
            -1,
        )

        # Neck, shoulders and upper clothing.
        cv2.ellipse(
            labels,
            (cx, y + int(fh * 2.14)),
            (max(1, int(fw * 1.60)), max(1, int(fh * 1.68))),
            0,
            0,
            360,
            cv2.GC_PR_FGD,
            -1,
        )

        # Definite foreground inside the face.
        cv2.ellipse(
            labels,
            (cx, cy),
            (max(1, int(fw * 0.29)), max(1, int(fh * 0.34))),
            0,
            0,
            360,
            cv2.GC_FGD,
            -1,
        )

        # Protect facial boundaries, hair and earrings.
        cv2.ellipse(
            protection,
            (cx, cy),
            (max(1, int(fw * 0.82)), max(1, int(fh * 1.00))),
            0,
            0,
            360,
            255,
            -1,
        )

    if not np.any(labels == cv2.GC_BGD):
        return None

    if not np.any(labels == cv2.GC_FGD):
        return None

    try:
        background_model = np.zeros((1, 65), np.float64)
        foreground_model = np.zeros((1, 65), np.float64)

        cv2.grabCut(
            small,
            labels,
            None,
            background_model,
            foreground_model,
            2,
            cv2.GC_INIT_WITH_MASK,
        )

    except cv2.error:
        log.warning("Background estimation unavailable")
        return None

    foreground = np.where(
        (labels == cv2.GC_FGD)
        | (labels == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    foreground = cv2.max(foreground, protection)

    coverage = float(np.mean(foreground > 0))

    if coverage < 0.06 or coverage > 0.94:
        return None

    radius = max(3, int(round(largest * 0.045)))

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1),
    )

    foreground = cv2.dilate(foreground, kernel)

    background = 1.0 - foreground.astype(np.float32) / 255.0

    background = _blur(
        background,
        max(2.0, radius * 0.75),
    )

    return _clip01(background).astype(np.float32)


# ---------------------------------------------------------------------------
# Public analysis
# ---------------------------------------------------------------------------

def analyze(
    image: np.ndarray,
    mode: str = "auto",
) -> Analysis:
    height, width = image.shape[:2]

    small = _small_image(image)

    ah, aw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    brightness = float(gray.mean())
    contrast = float(gray.std())
    saturation = float(hsv[..., 1].mean())

    sharpness = float(
        cv2.Laplacian(gray, cv2.CV_32F).var()
    )

    noise = _estimate_noise(image)
    blockiness = _blockiness(image)

    faces = _detect_faces(gray)
    eyes = _detect_eyes(gray, faces)

    image_type = _classify(
        gray=gray,
        small=small,
        faces=faces,
        noise=noise,
        brightness=brightness,
        sharpness=sharpness,
        saturation=saturation,
        blockiness=blockiness,
        original_long_side=max(height, width),
    )

    background = None

    if faces and mode not in ("colour", "denoise"):
        background = _background_mask(small, faces)

    if mode == "face":
        image_type = "portrait"

    result = Analysis(
        image_type=image_type,
        width=width,
        height=height,
        noise=noise,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        saturation=saturation,
        blockiness=blockiness,
        faces=faces,
        eyes=eyes,
        analysis_width=aw,
        analysis_height=ah,
        background=background,
    )

    log.info(
        "Natural analysis: %dx%d type=%s faces=%d eyes=%d "
        "noise=%.2f sharpness=%.2f blockiness=%.2f",
        width,
        height,
        image_type,
        len(faces),
        len(eyes),
        noise,
        sharpness,
        blockiness,
    )

    return result


# ---------------------------------------------------------------------------
# Regional masks
# ---------------------------------------------------------------------------

def _region_mask(
    shape: tuple,
    regions: list,
    analysis: Analysis,
    offset_x: int,
    offset_y: int,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    height, width = shape

    mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    if not regions:
        return mask

    sx = analysis.width / analysis.analysis_width
    sy = analysis.height / analysis.analysis_height

    for x, y, rw, rh in regions:
        cx = (x + rw * 0.5) * sx - offset_x
        cy = (y + rh * 0.5) * sy - offset_y

        rx = max(1.0, rw * sx * scale_x)
        ry = max(1.0, rh * sy * scale_y)

        left = max(0, int(np.floor(cx - rx)))
        right = min(width, int(np.ceil(cx + rx)) + 1)

        top = max(0, int(np.floor(cy - ry)))
        bottom = min(height, int(np.ceil(cy + ry)) + 1)

        if left >= right or top >= bottom:
            continue

        xx = (
            np.arange(left, right, dtype=np.float32) - cx
        ) / rx

        yy = (
            np.arange(top, bottom, dtype=np.float32) - cy
        ) / ry

        distance = (
            yy[:, None] ** 2
            + xx[None, :] ** 2
        )

        weight = 1.0 - _smoothstep(
            0.25,
            1.0,
            distance,
        )

        region = mask[top:bottom, left:right]

        np.maximum(region, weight, out=region)

    return mask


def _background_tile(
    analysis: Analysis,
    offset_x: int,
    offset_y: int,
    width: int,
    height: int,
) -> np.ndarray:
    if analysis.background is None:
        return np.zeros((height, width), dtype=np.float32)

    sx = analysis.analysis_width / analysis.width
    sy = analysis.analysis_height / analysis.height

    xs = (
        (np.arange(width, dtype=np.float32) + offset_x + 0.5)
        * sx
        - 0.5
    )

    ys = (
        (np.arange(height, dtype=np.float32) + offset_y + 0.5)
        * sy
        - 0.5
    )

    map_x, map_y = np.meshgrid(xs, ys)

    return cv2.remap(
        analysis.background,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _skin_mask(
    image: np.ndarray,
    face_mask: np.ndarray,
) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    cr = ycrcb[..., 1].astype(np.float32)
    cb = ycrcb[..., 2].astype(np.float32)

    skin = (
        _smoothstep(128.0, 139.0, cr)
        * (1.0 - _smoothstep(172.0, 187.0, cr))
        * _smoothstep(70.0, 86.0, cb)
        * (1.0 - _smoothstep(126.0, 141.0, cb))
    )

    # Face geometry provides protection even when the color
    # heuristic is uncertain under unusual lighting.
    skin = np.maximum(
        skin * (0.28 + 0.72 * face_mask),
        face_mask * 0.55,
    )

    return _clip01(_blur(skin, 1.6))


# ---------------------------------------------------------------------------
# Photographic tone processing
# ---------------------------------------------------------------------------

def _tone_delta(
    luminance: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> np.ndarray:
    x = luminance / 255.0

    if analysis.image_type in ("text", "anime"):
        return np.zeros_like(luminance)

    contrast_strength = float(
        np.clip(
            (67.0 - analysis.contrast) / 45.0,
            0.15,
            1.0,
        )
    )

    contrast_amount = (
        0.095
        * contrast_strength
        * float(np.clip(settings.COLOUR_CLAHE / 1.6, 0.0, 1.5))
    )

    if mode == "colour":
        contrast_amount *= 1.15

    # Gentle photographic S-curve.
    curve = (
        contrast_amount
        * x
        * (1.0 - x)
        * (2.0 * x - 1.0)
    )

    # Lift shadows only when the exposure needs it.
    darkness = float(
        np.clip(
            (120.0 - analysis.brightness) / 85.0,
            0.0,
            1.0,
        )
    )

    lift_amount = float(
        np.clip(settings.COLOUR_SHADOW_LIFT, 0.0, 0.25)
    )

    shadow_lift = (
        lift_amount
        * darkness
        * 1.65
        * x
        * (1.0 - x) ** 2
    )

    highlight_amount = float(
        np.clip(settings.COLOUR_HIGHLIGHT_RECOVERY, 0.0, 0.30)
    )

    highlight = (
        highlight_amount
        * 0.10
        * _smoothstep(0.80, 1.0, x)
        * (1.0 - x)
    )

    return (
        curve + shadow_lift - highlight
    ) * 255.0


def _apply_colour(
    image: np.ndarray,
    luminance: np.ndarray,
    skin: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> np.ndarray:
    if analysis.image_type in ("text", "anime"):
        return image

    if analysis.saturation < 3.0:
        return image

    x = luminance / 255.0

    midtones = 4.0 * x * (1.0 - x)

    highlights = _smoothstep(190.0, 245.0, luminance)

    maximum = image.max(axis=2)
    minimum = image.min(axis=2)

    chroma = maximum - minimum

    coloured = _smoothstep(5.0, 28.0, chroma)

    warm_strength = float(
        np.clip(settings.COLOUR_WHITE_BALANCE, 0.0, 1.0)
    )

    warmth = (
        2.6
        * warm_strength
        * midtones
        * (1.0 - highlights)
        * coloured
        * (1.0 - 0.40 * skin)
    )

    if mode == "colour":
        warmth *= 1.2

    # OpenCV channel order: B, G, R.
    image[..., 0] -= warmth * 0.65
    image[..., 2] += warmth * 0.85

    saturation_amount = float(
        np.clip(settings.COLOUR_SATURATION, -0.12, 0.12)
    )

    vibrance_amount = float(
        np.clip(settings.COLOUR_VIBRANCE, 0.0, 0.35)
    )

    selective = (
        saturation_amount * 0.45
        + vibrance_amount
        * 0.20
        * (1.0 - _smoothstep(25.0, 145.0, chroma))
    )

    selective *= (
        coloured
        * (1.0 - 0.80 * skin)
        * (1.0 - highlights)
    )

    if mode == "colour":
        selective *= 1.35

    image += (
        image - luminance[..., None]
    ) * selective[..., None]

    return image


# ---------------------------------------------------------------------------
# Adaptive denoising
# ---------------------------------------------------------------------------

def _denoise(
    image: np.ndarray,
    luminance: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "colour":
        return image.astype(np.float32), luminance

    if analysis.image_type == "text" and mode != "denoise":
        return image.astype(np.float32), luminance

    strength = float(
        np.clip(settings.DENOISE_STRENGTH / 6.0, 0.0, 2.0)
    )

    compression = float(
        np.clip((analysis.blockiness - 1.20) / 1.3, 0.0, 1.0)
    )

    noise = float(analysis.noise)

    amount = float(
        np.clip(
            ((noise - 0.55) / 8.5) + compression * 0.24,
            0.0,
            0.85,
        )
    )

    if mode == "denoise":
        amount = max(amount, 0.40)

    amount = float(np.clip(amount * strength, 0.0, 0.90))

    if amount <= 0.015:
        return image.astype(np.float32), luminance

    sigma_color = float(
        np.clip(5.0 + noise * 1.8, 5.0, 30.0)
    )

    clean_y = cv2.bilateralFilter(
        luminance,
        d=5,
        sigmaColor=sigma_color,
        sigmaSpace=1.8,
    )

    gx = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gy = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    magnitude = cv2.magnitude(gx, gy) / 8.0

    edges = _smoothstep(
        max(3.0, noise),
        max(14.0, noise * 3.5),
        magnitude,
    )

    blend = (
        amount
        * (1.0 - 0.72 * edges)
        * (1.0 - 0.52 * skin)
        * (1.0 - 0.85 * eyes)
    )

    if mode == "denoise":
        blend = np.minimum(blend * 1.30, 0.88)

    new_y = luminance + (clean_y - luminance) * blend

    # Mild, edge-aware color cleanup.
    original = image.astype(np.float32)

    chroma = original - luminance[..., None]

    color_blur = _blur(chroma, 0.85)

    color_blend = (
        amount
        * 0.75
        * (1.0 - 0.88 * edges)
    )

    chroma += (
        color_blur - chroma
    ) * color_blend[..., None]

    output = chroma + new_y[..., None]

    return output, new_y


# ---------------------------------------------------------------------------
# Detail enhancement
# ---------------------------------------------------------------------------

def _detail_delta(
    luminance: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    background: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> np.ndarray:
    if mode == "colour":
        return np.zeros_like(luminance)

    radius = float(
        np.clip(settings.SHARPEN_RADIUS, 0.55, 1.8)
    )

    amount = float(
        np.clip(settings.SHARPEN_AMOUNT, 0.0, 1.25)
    )

    if amount <= 0.0:
        return np.zeros_like(luminance)

    if mode == "denoise":
        amount *= 0.32

    if mode == "enhance":
        amount *= 1.08

    if analysis.image_type == "anime":
        amount *= 0.45

    if analysis.image_type == "text":
        amount *= 0.55

    if analysis.sharpness > 550:
        amount *= 0.78

    if analysis.sharpness < 75:
        amount *= 1.12

    fine_base = _blur(luminance, radius * 0.68)
    medium_base = _blur(luminance, radius * 1.55)

    fine = luminance - fine_base
    medium = fine_base - medium_base

    threshold = max(
        0.55,
        float(settings.SHARPEN_THRESHOLD) * 0.45,
        analysis.noise * 0.85,
    )

    fine_gate = _smoothstep(
        threshold,
        threshold * 2.3 + 1.2,
        np.abs(fine),
    )

    medium_gate = _smoothstep(
        threshold * 0.70,
        threshold * 2.0 + 1.0,
        np.abs(medium),
    )

    # Suppress strong edge overshoot.
    edge_guard = (
        1.0
        - 0.72 * _smoothstep(
            16.0,
            48.0,
            np.abs(fine) + np.abs(medium),
        )
    )

    # Preserve pores without exaggerated skin sharpening.
    texture_weight = (
        1.0
        - 0.55 * skin
        + 0.68 * eyes
    )

    # Background should not compete with the subject.
    texture_weight *= 1.0 - 0.78 * background

    # Avoid sharpening extremely dark regions or near-white areas.
    shadow_guard = _smoothstep(5.0, 32.0, luminance)

    highlight_guard = (
        1.0 - 0.78 * _smoothstep(
            220.0,
            253.0,
            luminance,
        )
    )

    detail = (
        fine * fine_gate * 1.05
        + medium * medium_gate * 0.48
    )

    detail *= (
        amount
        * texture_weight
        * edge_guard
        * shadow_guard
        * highlight_guard
    )

    maximum_delta = (
        5.5
        + 2.8 * eyes
        - 2.1 * skin
    )

    detail = np.clip(
        detail,
        -maximum_delta,
        maximum_delta,
    )

    # Local extrema limiting:
    # prevent the sharpened luminance from extending strongly
    # beyond the local brightness range.
    kernel = np.ones((3, 3), dtype=np.uint8)

    local_min = cv2.erode(luminance, kernel)
    local_max = cv2.dilate(luminance, kernel)

    limited = np.minimum(
        np.maximum(
            luminance + detail,
            local_min - 0.35,
        ),
        local_max + 0.35,
    )

    return limited - luminance


# ---------------------------------------------------------------------------
# Jewellery, metallic details and catchlights
# ---------------------------------------------------------------------------

def _highlight_delta(
    luminance: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    background: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> np.ndarray:
    if mode in ("denoise", "colour"):
        return np.zeros_like(luminance)

    if analysis.image_type in ("text", "anime"):
        return np.zeros_like(luminance)

    local_base = _blur(luminance, 1.55)

    local_peak = np.maximum(
        luminance - local_base,
        0.0,
    )

    bright = _smoothstep(155.0, 223.0, luminance)

    headroom = (
        1.0 - _smoothstep(
            232.0,
            254.0,
            luminance,
        )
    )

    sparkle = _smoothstep(
        max(4.0, analysis.noise * 1.3),
        22.0 + analysis.noise,
        local_peak,
    )

    strength = 2.3

    if analysis.image_type == "jewellery":
        strength = 3.5

    weight = (
        bright
        * headroom
        * sparkle
        * (1.0 - 0.88 * skin)
        * (1.0 - 0.80 * background)
    )

    # Existing eye catchlights only.
    weight += (
        eyes
        * bright
        * headroom
        * sparkle
        * 0.45
    )

    delta = strength * weight

    return np.minimum(
        delta,
        np.maximum(0.0, 253.0 - luminance),
    )


# ---------------------------------------------------------------------------
# Background softening
# ---------------------------------------------------------------------------

def _soften_background(
    image: np.ndarray,
    luminance: np.ndarray,
    background: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    analysis: Analysis,
    mode: str,
) -> np.ndarray:
    if analysis.background is None:
        return image

    if mode in ("colour", "denoise"):
        return image

    if not np.any(background > 0.05):
        return image

    long_side = max(analysis.height, analysis.width)

    sigma = float(
        np.clip(
            long_side / 1300.0,
            0.85,
            3.0,
        )
    )

    gx = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gy = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    edges = cv2.magnitude(gx, gy) / 8.0

    edge_protection = (
        1.0 - 0.75 * _smoothstep(
            14.0,
            42.0,
            edges,
        )
    )

    blend = (
        background
        * 0.33
        * edge_protection
        * (1.0 - 0.90 * skin)
        * (1.0 - eyes)
    )

    # Mask-normalized filtering avoids pulling large amounts
    # of foreground color into the background.
    weights = _blur(background, sigma)

    weighted_image = _blur(
        image * background[..., None],
        sigma,
    )

    blurred = weighted_image / np.maximum(
        weights[..., None],
        1e-4,
    )

    blend *= _smoothstep(
        0.12,
        0.60,
        weights,
    )

    return image + (
        blurred - image
    ) * blend[..., None]


# ---------------------------------------------------------------------------
# Tile processing
# ---------------------------------------------------------------------------

def _process_tile(
    image: np.ndarray,
    analysis: Analysis,
    mode: str,
    offset_x: int,
    offset_y: int,
) -> np.ndarray:
    height, width = image.shape[:2]

    face_mask = _region_mask(
        shape=(height, width),
        regions=analysis.faces,
        analysis=analysis,
        offset_x=offset_x,
        offset_y=offset_y,
        scale_x=0.65,
        scale_y=0.74,
    )

    eye_mask = _region_mask(
        shape=(height, width),
        regions=analysis.eyes,
        analysis=analysis,
        offset_x=offset_x,
        offset_y=offset_y,
        scale_x=0.72,
        scale_y=0.68,
    )

    background = _background_tile(
        analysis,
        offset_x,
        offset_y,
        width,
        height,
    )

    skin = _skin_mask(image, face_mask)

    skin *= 1.0 - eye_mask

    if analysis.image_type in ("text", "anime"):
        skin.fill(0.0)

    luminance = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float32)

    result, clean_y = _denoise(
        image,
        luminance,
        skin,
        eye_mask,
        analysis,
        mode,
    )

    if mode == "denoise":
        tone = np.zeros_like(clean_y)
    else:
        tone = _tone_delta(
            clean_y,
            analysis,
            mode,
        )

    detail = _detail_delta(
        clean_y,
        skin,
        eye_mask,
        background,
        analysis,
        mode,
    )

    sparkle = _highlight_delta(
        clean_y,
        skin,
        eye_mask,
        background,
        analysis,
        mode,
    )

    total_delta = tone + detail + sparkle

    # Limit the luminance change to available RGB headroom,
    # reducing clipping-induced hue shifts.
    positive_room = np.maximum(
        0.0,
        255.0 - result.max(axis=2),
    )

    negative_room = np.maximum(
        0.0,
        result.min(axis=2),
    )

    total_delta = np.clip(
        total_delta,
        -negative_room,
        positive_room,
    )

    result += total_delta[..., None]

    new_y = clean_y + total_delta

    if mode != "denoise":
        result = _apply_colour(
            result,
            new_y,
            skin,
            analysis,
            mode,
        )

    result = _soften_background(
        result,
        new_y,
        background,
        skin,
        eye_mask,
        analysis,
        mode,
    )

    return _uint8(result)


# ---------------------------------------------------------------------------
# Public processing entry point
# ---------------------------------------------------------------------------

def enhance(
    image: np.ndarray,
    analysis: Analysis,
    mode: str = "auto",
) -> np.ndarray:
    """
    Enhance the supplied BGR image without resizing or cropping it.

    Overlapping tiles prevent full-frame float32 working buffers
    from consuming excessive memory.
    """

    if (
        image is None
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError(
            "Natural enhancement requires a three-channel BGR image."
        )

    height, width = image.shape[:2]

    if (
        height != analysis.height
        or width != analysis.width
    ):
        raise ValueError(
            "Image dimensions do not match the analysis data."
        )

    if min(height, width) < 3:
        return image.copy()

    output = np.empty_like(image)

    tile_size = _tile_size()
    overlap = TILE_OVERLAP

    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            end_y = min(y + tile_size, height)
            end_x = min(x + tile_size, width)

            read_y = max(0, y - overlap)
            read_x = max(0, x - overlap)

            read_end_y = min(height, end_y + overlap)
            read_end_x = min(width, end_x + overlap)

            tile = np.ascontiguousarray(
                image[
                    read_y:read_end_y,
                    read_x:read_end_x,
                ]
            )

            processed = _process_tile(
                image=tile,
                analysis=analysis,
                mode=mode,
                offset_x=read_x,
                offset_y=read_y,
            )

            crop_y = y - read_y
            crop_x = x - read_x

            output[y:end_y, x:end_x] = processed[
                crop_y:crop_y + end_y - y,
                crop_x:crop_x + end_x - x,
            ]

            del tile
            del processed

    return output
