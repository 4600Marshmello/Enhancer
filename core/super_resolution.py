"""
Photographic neural super-resolution.

Pipeline
--------
1. Native-resolution JPEG deblocking.
2. Real-ESRGAN General x4v3 ONNX inference.
3. Globally aligned tiled reconstruction.
4. Frequency-separated luminance reconstruction.
5. Skin-aware texture preservation.
6. Local halo suppression.
7. Lanczos-relative structural sharpness verification.
8. Restrained monochromatic grain.
9. Fixed-quality JPEG 4:4:4 export.

The neural network is mandatory for high-resolution processing.
There is no silent interpolation-only fallback.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading

from pathlib import Path

import cv2
import numpy as np
import psutil

from PIL import Image, JpegImagePlugin

from core.base import EnhanceError


log = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _floating(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))

        if not math.isfinite(value):
            return default

        return value

    except (TypeError, ValueError):
        return default


ENGINE = "onnx"

MODEL_PATH = Path(
    os.getenv(
        "SR_ONNX_MODEL",
        "/app/sr_weights/realesr-general-x4v3.onnx",
    )
)

CPU_THREADS = max(
    1,
    min(8, _integer("SR_CPU_THREADS", 1)),
)

TILE_SIZE = max(
    48,
    min(192, _integer("SR_TILE_SIZE", 80)),
)

# 34 convolution layers require sufficient surrounding context.
TILE_PADDING = max(
    40,
    min(80, _integer("SR_TILE_PADDING", 40)),
)

MAX_INPUT_PIXELS = max(
    1_000_000,
    _integer("SR_MAX_NATIVE_PIXELS", 8_000_000),
)

MAX_NATIVE_PIXELS = MAX_INPUT_PIXELS

MAX_OUTPUT_PIXELS = max(
    1_000_000,
    _integer("SR_MAX_OUTPUT_PIXELS", 15_000_000),
)

MEMORY_LIMIT_MB = max(
    256,
    _integer("SR_MEMORY_LIMIT_MB", 512),
)

# Fixed export specification.
JPEG_QUALITY = 97

JPEG_SUBSAMPLING = 0

# Independent of legacy SR_DETAIL_STRENGTH values.
DETAIL_STRENGTH = float(
    np.clip(
        _floating("SR_RECONSTRUCTION_STRENGTH", 0.90),
        0.40,
        1.30,
    )
)

GRAIN = float(
    np.clip(
        _floating("SR_FINE_GRAIN", 0.58),
        0.0,
        1.25,
    )
)

STRIP_HEIGHT = max(
    32,
    min(128, _integer("SR_STRIP_HEIGHT", 64)),
)

STRIP_PADDING = 24

# A passing result must improve both structural edge response
# and fine-scale gradient concentration.
MIN_EDGE_GAIN = 1.015

MIN_ACUTANCE_GAIN = 1.005

MIN_EDGE_PIXELS = 512

_SESSION = None

_INPUT_NAME = None

_OUTPUT_NAME = None

_SESSION_LOCK = threading.RLock()

_INFERENCE_LOCK = threading.RLock()


# ============================================================
# Basic numerical utilities
# ============================================================

def _clip01(value):
    return np.clip(value, 0.0, 1.0)


def _smooth(low, high, value):
    x = _clip01(
        (value - low) / max(high - low, 1e-6)
    )

    return x * x * (3.0 - 2.0 * x)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101,
    )


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def _u8(image: np.ndarray) -> np.ndarray:
    return np.clip(
        np.rint(image),
        0,
        255,
    ).astype(np.uint8)


def _gradient(image: np.ndarray):
    gx = cv2.Sobel(
        image,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
        scale=0.125,
        borderType=cv2.BORDER_REFLECT_101,
    )

    gy = cv2.Sobel(
        image,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
        scale=0.125,
        borderType=cv2.BORDER_REFLECT_101,
    )

    return gx, gy


def _magnitude(image: np.ndarray) -> np.ndarray:
    gx, gy = _gradient(image)

    return cv2.magnitude(gx, gy)


def _resize(
    image: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image.copy()

    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_LANCZOS4,
    )


# ============================================================
# Memory awareness
# ============================================================

def available_memory_mb() -> float:
    system_available = (
        psutil.virtual_memory().available
        / (1024 * 1024)
    )

    available = float(system_available)

    try:
        rss = (
            psutil.Process().memory_info().rss
            / (1024 * 1024)
        )

        available = min(
            available,
            max(0.0, MEMORY_LIMIT_MB - rss),
        )

    except Exception:
        pass

    # cgroup v2 and v1 support.
    locations = (
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
        ),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    )

    for limit_path, current_path in locations:
        try:
            limit_text = Path(limit_path).read_text().strip()

            if limit_text == "max":
                continue

            limit = int(limit_text)

            current = int(
                Path(current_path).read_text().strip()
            )

            if 0 < limit < (1 << 60):
                available = min(
                    available,
                    max(
                        0.0,
                        (limit - current) / (1024 * 1024),
                    ),
                )

        except (OSError, ValueError):
            continue

    return available


def check_budget(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> None:
    if min(
        width,
        height,
        target_width,
        target_height,
    ) < 1:
        raise EnhanceError(
            "Invalid image dimensions."
        )

    original_pixels = width * height

    output_pixels = target_width * target_height

    if original_pixels > MAX_INPUT_PIXELS:
        raise EnhanceError(
            "The original image exceeds the configured "
            "native-resolution processing limit."
        )

    if output_pixels > MAX_OUTPUT_PIXELS:
        raise EnhanceError(
            "The requested output exceeds the configured "
            "high-resolution pixel limit."
        )

    # Estimate retained images, padded model workspace,
    # frequency-processing strips and encoder workspace.
    tile_side = TILE_SIZE + 2 * TILE_PADDING

    estimated_bytes = (
        original_pixels * 10
        + output_pixels * 10
        + tile_side * tile_side * 950
        + max(target_width, target_height)
        * (STRIP_HEIGHT + 2 * STRIP_PADDING)
        * 112
        + 32 * 1024 * 1024
    )

    estimated_mb = estimated_bytes / (1024 * 1024)

    free_mb = available_memory_mb()

    log.info(
        "SR_BUDGET source=%dx%d target=%dx%d "
        "estimated=%.1fMB available=%.1fMB",
        width,
        height,
        target_width,
        target_height,
        estimated_mb,
        free_mb,
    )

    if free_mb > 0 and free_mb < estimated_mb:
        raise EnhanceError(
            "Insufficient available memory for full-quality "
            "neural enhancement. Increase the server memory "
            "or submit a smaller original."
        )


# ============================================================
# JPEG deblocking
# ============================================================

def _deblock_axis(
    plane: np.ndarray,
    strength: float,
) -> None:
    """
    Correct weak discontinuities at native JPEG block boundaries.

    Strong real edges and fine structures are protected.
    Plane is a floating-point luminance or chroma channel.
    """

    width = plane.shape[1]

    if width < 12:
        return

    for x in range(8, width - 2, 8):
        a = plane[:, x - 2].copy()
        b = plane[:, x - 1].copy()
        c = plane[:, x].copy()
        d = plane[:, x + 1].copy()

        jump = c - b

        distance = np.abs(jump)

        inside = (
            np.abs(b - a)
            + np.abs(d - c)
        ) * 0.5

        # Discontinuity relative to the neighbouring slopes.
        excess = np.maximum(
            distance - inside * 1.35,
            0.0,
        )

        boundary = _smooth(
            0.8,
            5.0,
            excess,
        )

        weak_edge = (
            1.0
            - _smooth(10.0, 27.0, distance)
        )

        smooth_region = (
            1.0
            - _smooth(5.0, 16.0, inside)
        )

        weight = (
            boundary
            * weak_edge
            * smooth_region
            * strength
        )

        correction = np.clip(
            jump * 0.34 * weight,
            -4.5,
            4.5,
        )

        plane[:, x - 1] = b + correction

        plane[:, x] = c - correction

        plane[:, x - 2] = a + correction * 0.17

        plane[:, x + 1] = d - correction * 0.17


def deblock_jpeg(
    image: np.ndarray,
) -> np.ndarray:
    """
    Native-grid JPEG deblocking.

    This deliberately avoids whole-image bilateral smoothing
    or aggressive non-local means denoising.
    """

    ycc = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2YCrCb,
    )

    for index, strength in (
        (0, 0.86),
        (1, 0.56),
        (2, 0.56),
    ):
        plane = ycc[:, :, index].astype(
            np.float32
        )

        _deblock_axis(plane, strength)

        _deblock_axis(plane.T, strength)

        ycc[:, :, index] = _u8(plane)

        del plane

    return cv2.cvtColor(
        ycc,
        cv2.COLOR_YCrCb2BGR,
    )


# ============================================================
# Neural network loading
# ============================================================

def _load_session():
    global _SESSION
    global _INPUT_NAME
    global _OUTPUT_NAME

    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION

        try:
            import onnxruntime as ort

        except ImportError as exc:
            raise EnhanceError(
                "ONNX Runtime is not installed. "
                "Rebuild the application using its Dockerfile."
            ) from exc

        if not MODEL_PATH.is_file():
            raise EnhanceError(
                "The Real-ESRGAN ONNX model is missing. "
                "Neural enhancement cannot continue."
            )

        if MODEL_PATH.stat().st_size < 1_000_000:
            raise EnhanceError(
                "The Real-ESRGAN model file is incomplete."
            )

        options = ort.SessionOptions()

        options.intra_op_num_threads = CPU_THREADS

        options.inter_op_num_threads = 1

        options.enable_cpu_mem_arena = False

        options.enable_mem_pattern = False

        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        try:
            session = ort.InferenceSession(
                str(MODEL_PATH),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            input_name = session.get_inputs()[0].name

            output_name = session.get_outputs()[0].name

            sample = np.zeros(
                (1, 3, 16, 16),
                dtype=np.float32,
            )

            result = session.run(
                [output_name],
                {input_name: sample},
            )[0]

            if result.shape != (1, 3, 64, 64):
                raise RuntimeError(
                    f"Unexpected output shape: {result.shape}"
                )

            if not np.isfinite(result).all():
                raise RuntimeError(
                    "The model produced invalid values."
                )

        except Exception as exc:
            log.exception("SR_MODEL_INITIALIZATION_FAILED")

            raise EnhanceError(
                "The neural super-resolution model "
                "could not be initialized."
            ) from exc

        _INPUT_NAME = input_name

        _OUTPUT_NAME = output_name

        _SESSION = session

        log.info(
            "SR_MODEL_READY model=%s provider=CPU threads=%d",
            MODEL_PATH.name,
            CPU_THREADS,
        )

        return _SESSION


# ============================================================
# Tiled Real-ESRGAN inference
# ============================================================

def _infer_tile(
    tile: np.ndarray,
) -> np.ndarray:
    """
    Neural inference on a padded BGR tile.

    Returns a floating-point luminance image at exactly 4x.
    """

    session = _load_session()

    rgb = cv2.cvtColor(
        tile,
        cv2.COLOR_BGR2RGB,
    )

    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    )

    tensor *= 1.0 / 255.0

    try:
        prediction = session.run(
            [_OUTPUT_NAME],
            {_INPUT_NAME: tensor},
        )[0]

    except Exception as exc:
        log.exception("SR_TILE_INFERENCE_FAILED")

        raise EnhanceError(
            "Neural tile reconstruction failed. "
            "No interpolation-only fallback was used."
        ) from exc

    expected = (
        1,
        3,
        tile.shape[0] * 4,
        tile.shape[1] * 4,
    )

    if prediction.shape != expected:
        raise EnhanceError(
            "The neural network returned an unexpected "
            "tile resolution."
        )

    if not np.isfinite(prediction).all():
        raise EnhanceError(
            "The neural network produced invalid pixel values."
        )

    # Use neural luminance only. Never directly replace
    # the photograph's chromatic information.
    luminance = (
        prediction[0, 0] * 0.299
        + prediction[0, 1] * 0.587
        + prediction[0, 2] * 0.114
    )

    luminance *= 255.0

    np.clip(
        luminance,
        0.0,
        255.0,
        out=luminance,
    )

    return luminance


def reconstruct(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    denoise_strength: float = 0.20,
) -> np.ndarray:
    """
    Reconstruct at native input resolution using overlapping
    context and globally aligned target coordinates.

    The existing progress worker wraps this function and
    _infer_tile(), so their interfaces are intentionally stable.

    The denoise strength is baked into the Docker-exported model.
    """

    del denoise_strength

    height, width = image.shape[:2]

    _load_session()

    result = np.empty(
        (target_height, target_width),
        dtype=np.uint8,
    )

    scale_x = target_width / width

    scale_y = target_height / height

    total_tiles = (
        math.ceil(width / TILE_SIZE)
        * math.ceil(height / TILE_SIZE)
    )

    log.info(
        "SR_INFERENCE_STARTED tiles=%d tile_size=%d "
        "padding=%d scale_x=%.4f scale_y=%.4f",
        total_tiles,
        TILE_SIZE,
        TILE_PADDING,
        scale_x,
        scale_y,
    )

    completed = 0

    for y0 in range(0, height, TILE_SIZE):
        y1 = min(height, y0 + TILE_SIZE)

        py0 = max(0, y0 - TILE_PADDING)

        py1 = min(height, y1 + TILE_PADDING)

        oy0 = round(y0 * target_height / height)

        oy1 = round(y1 * target_height / height)

        for x0 in range(0, width, TILE_SIZE):
            x1 = min(width, x0 + TILE_SIZE)

            px0 = max(0, x0 - TILE_PADDING)

            px1 = min(width, x1 + TILE_PADDING)

            ox0 = round(x0 * target_width / width)

            ox1 = round(x1 * target_width / width)

            tile = np.ascontiguousarray(
                image[py0:py1, px0:px1]
            )

            neural = _infer_tile(tile)

            if ox1 <= ox0 or oy1 <= oy0:
                del neural
                del tile

                completed += 1

                continue

            # Suppress aliasing when reducing the native 4x
            # network prediction to the exact requested size.
            ratio_x = 4.0 / scale_x

            ratio_y = 4.0 / scale_y

            sigma_x = (
                0.48 * math.sqrt(
                    max(0.0, ratio_x * ratio_x - 1.0)
                )
            )

            sigma_y = (
                0.48 * math.sqrt(
                    max(0.0, ratio_y * ratio_y - 1.0)
                )
            )

            if max(sigma_x, sigma_y) > 0.35:
                neural = cv2.GaussianBlur(
                    neural,
                    (0, 0),
                    sigmaX=max(0.01, sigma_x),
                    sigmaY=max(0.01, sigma_y),
                    borderType=cv2.BORDER_REFLECT_101,
                )

            # Pixel-centre mapping is global, not tile-relative.
            # This prevents rounding drift at tile boundaries.
            xs = (
                (
                    np.arange(
                        ox0,
                        ox1,
                        dtype=np.float32,
                    )
                    + 0.5
                )
                * (4.0 * width / target_width)
                - 0.5
                - 4.0 * px0
            )

            # Use small remapping strips for large scale factors.
            for sy in range(oy0, oy1, 128):
                ey = min(oy1, sy + 128)

                ys = (
                    (
                        np.arange(
                            sy,
                            ey,
                            dtype=np.float32,
                        )
                        + 0.5
                    )
                    * (4.0 * height / target_height)
                    - 0.5
                    - 4.0 * py0
                )

                map_x, map_y = np.meshgrid(
                    xs,
                    ys,
                )

                sampled = cv2.remap(
                    neural,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )

                result[sy:ey, ox0:ox1] = _u8(
                    sampled
                )

                del map_x
                del map_y
                del sampled

            completed += 1

            del neural
            del tile

            if completed % 50 == 0:
                log.info(
                    "SR_TILE_PROGRESS completed=%d total=%d",
                    completed,
                    total_tiles,
                )

    log.info(
        "SR_INFERENCE_FINISHED tiles=%d",
        completed,
    )

    return result


# ============================================================
# Face detection and protection
# ============================================================

def detect_faces(
    image: np.ndarray,
    target_width: int,
    target_height: int,
) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]

    scale = min(
        1.0,
        900.0 / max(height, width),
    )

    if scale < 1.0:
        preview = cv2.resize(
            image,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

    else:
        preview = image

    gray = _gray(preview)

    try:
        detector = cv2.CascadeClassifier(
            str(
                Path(cv2.data.haarcascades)
                / "haarcascade_frontalface_default.xml"
            )
        )

        if detector.empty():
            return []

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.10,
            minNeighbors=5,
            minSize=(32, 32),
        )

    except (cv2.error, AttributeError):
        return []

    sx = target_width / preview.shape[1]

    sy = target_height / preview.shape[0]

    regions = []

    for x, y, w, h in faces:
        regions.append(
            (
                round(float(x) * sx),
                round(float(y) * sy),
                round(float(w) * sx),
                round(float(h) * sy),
            )
        )

    return regions


def _face_mask(
    shape: tuple[int, int],
    offset_y: int,
    faces: list,
) -> np.ndarray:
    height, width = shape

    mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    for x, y, w, h in faces:
        if y + h < offset_y:
            continue

        if y > offset_y + height:
            continue

        cv2.ellipse(
            mask,
            (
                int(x + w * 0.50),
                int(y + h * 0.52 - offset_y),
            ),
            (
                max(1, int(w * 0.48)),
                max(1, int(h * 0.57)),
            ),
            0,
            0,
            360,
            1.0,
            -1,
        )

    if faces:
        mask = _blur(mask, 4.0)

    return mask


def _skin_mask(
    reference: np.ndarray,
    luminance: np.ndarray,
    texture: np.ndarray,
    face_mask: np.ndarray,
) -> np.ndarray:
    ycc = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2YCrCb,
    )

    cr = ycc[:, :, 1].astype(np.float32)

    cb = ycc[:, :, 2].astype(np.float32)

    # Soft colour likelihood, not a hard skin classification.
    chroma = np.exp(
        -0.5
        * (
            ((cr - 151.0) / 20.0) ** 2
            + ((cb - 110.0) / 22.0) ** 2
        )
    )

    exposure = (
        _smooth(12.0, 45.0, luminance)
        * (
            1.0
            - _smooth(225.0, 251.0, luminance)
        )
    )

    # Highly textured structures, including eyelashes,
    # eyebrows, iris boundaries and embroidery, escape
    # most of the skin protection.
    smoothness = (
        1.0
        - _smooth(3.0, 13.0, texture)
    )

    likelihood = (
        chroma
        * exposure
        * (0.35 + 0.65 * face_mask)
        * smoothness
    )

    return _clip01(
        _blur(likelihood, 1.25)
    )


# ============================================================
# Luminance-only colour protection
# ============================================================

def _apply_luminance_delta(
    bgr: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    """
    Apply an equal change to all three original channels.

    The change is bounded by the available RGB headroom.
    This avoids clipping a single colour channel and changing
    hue unnecessarily.
    """

    minimum = np.min(
        bgr,
        axis=2,
    ).astype(np.float32)

    maximum = np.max(
        bgr,
        axis=2,
    ).astype(np.float32)

    bounded = np.minimum(
        np.maximum(delta, -minimum),
        255.0 - maximum,
    )

    bounded = np.rint(
        bounded
    ).astype(np.int16)

    result = (
        bgr.astype(np.int16)
        + bounded[:, :, None]
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


# ============================================================
# Frequency-separated detail reconstruction
# ============================================================

def _fuse_strip(
    reference: np.ndarray,
    neural: np.ndarray,
    faces: list,
    offset_y: int,
    strength: float,
) -> np.ndarray:
    """
    Recover structure at multiple spatial frequencies.

    Low frequency:
        Original exposure, colour and tonal structure.

    Medium frequency:
        Printed patterns, folds, embroidery and edge definition.

    Fine frequency:
        Fabric weave, eyelashes, hair and jewellery boundaries.
    """

    ref = _gray(reference).astype(np.float32)

    sr = neural.astype(np.float32)

    # --------------------------------------------------------
    # Reference frequency decomposition
    # --------------------------------------------------------

    ref_fine_blur = _blur(ref, 0.82)

    ref_medium_blur = _blur(ref, 2.10)

    ref_low = _blur(ref, 4.20)

    reference_fine = ref - ref_fine_blur

    reference_medium = (
        ref_fine_blur - ref_medium_blur
    )

    reference_structure = (
        ref_medium_blur - ref_low
    )

    # --------------------------------------------------------
    # Neural frequency decomposition
    # --------------------------------------------------------

    sr_fine_blur = _blur(sr, 0.82)

    sr_medium_blur = _blur(sr, 2.10)

    sr_low = _blur(sr, 4.20)

    neural_fine = sr - sr_fine_blur

    neural_medium = (
        sr_fine_blur - sr_medium_blur
    )

    neural_structure = (
        sr_medium_blur - sr_low
    )

    # --------------------------------------------------------
    # Structural evidence from the original photograph
    # --------------------------------------------------------

    original_gradient = _magnitude(
        _blur(ref, 0.65)
    )

    local_activity = _blur(
        np.abs(reference_medium)
        + np.abs(reference_fine) * 1.8,
        1.35,
    )

    texture = _smooth(
        0.65,
        5.8,
        local_activity,
    )

    edge = _smooth(
        1.2,
        12.0,
        original_gradient,
    )

    structure = np.maximum(
        texture,
        edge,
    )

    # Protect nearly uniform areas.
    evidence = (
        0.08
        + 0.92 * structure
    )

    # --------------------------------------------------------
    # Skin-aware detail preservation
    # --------------------------------------------------------

    face = _face_mask(
        ref.shape,
        offset_y,
        faces,
    )

    skin = _skin_mask(
        reference,
        ref,
        local_activity,
        face,
    )

    # Smooth skin receives much less enhancement,
    # while naturally present skin texture remains untouched.
    skin_protection = (
        1.0 - 0.78 * skin
    )

    # Preserve highlights, particularly reflective jewellery.
    highlight_protection = (
        1.0
        - 0.70 * _smooth(224.0, 251.0, ref)
    )

    shadow_protection = (
        0.55
        + 0.45 * _smooth(8.0, 38.0, ref)
    )

    protection = (
        skin_protection
        * highlight_protection
        * shadow_protection
    )

    # --------------------------------------------------------
    # Directional agreement
    # --------------------------------------------------------

    rgx, rgy = _gradient(
        _blur(ref, 0.85)
    )

    ngx, ngy = _gradient(
        _blur(sr, 0.85)
    )

    reference_magnitude = cv2.magnitude(
        rgx,
        rgy,
    )

    neural_magnitude = cv2.magnitude(
        ngx,
        ngy,
    )

    agreement = (
        rgx * ngx + rgy * ngy
    ) / (
        reference_magnitude
        * neural_magnitude
        + 0.50
    )

    agreement = _clip01(
        (agreement + 0.15) / 1.15
    )

    neural_confidence = (
        0.30 + 0.70 * agreement
    )

    # --------------------------------------------------------
    # Neural residuals, protected against smoothing
    # --------------------------------------------------------

    fine_residual = (
        neural_fine - reference_fine
    )

    medium_residual = (
        neural_medium - reference_medium
    )

    structure_residual = (
        neural_structure - reference_structure
    )

    # Do not allow a smoother network prediction to erase
    # strong existing photographic detail.
    preserve_fine = (
        np.abs(neural_fine)
        < np.abs(reference_fine)
    )

    preserve_medium = (
        np.abs(neural_medium)
        < np.abs(reference_medium)
    )

    fine_residual = np.where(
        preserve_fine,
        fine_residual * 0.16,
        fine_residual,
    )

    medium_residual = np.where(
        preserve_medium,
        medium_residual * 0.22,
        medium_residual,
    )

    local_limit = (
        1.25
        + 5.50 * texture
        + 8.00 * edge
    )

    fine_residual = np.clip(
        fine_residual,
        -local_limit,
        local_limit,
    )

    medium_residual = np.clip(
        medium_residual,
        -local_limit * 1.15,
        local_limit * 1.15,
    )

    structure_residual = np.clip(
        structure_residual,
        -4.0,
        4.0,
    )

    # --------------------------------------------------------
    # Texture and fine-edge recovery
    # --------------------------------------------------------

    neural_detail = (
        fine_residual * 0.94
        + medium_residual * 0.78
        + structure_residual * 0.22
    )

    neural_detail *= neural_confidence

    # Small reference-based acutance component.
    # The original remains the structural anchor.
    reference_detail = (
        reference_fine * 0.40
        + reference_medium * 0.22
    )

    reference_detail *= (
        0.35
        + 0.65 * structure
    )

    # Extra fine structure only where both inputs provide
    # supporting evidence.
    micro_detail = (
        neural_fine
        * 0.16
        * texture
        * neural_confidence
    )

    delta = (
        neural_detail
        + reference_detail
        + micro_detail
    )

    delta *= (
        strength
        * evidence
        * protection
    )

    # --------------------------------------------------------
    # Halo suppression
    # --------------------------------------------------------

    kernel = np.ones(
        (5, 5),
        dtype=np.uint8,
    )

    local_min = cv2.erode(
        ref,
        kernel,
    )

    local_max = cv2.dilate(
        ref,
        kernel,
    )

    local_range = local_max - local_min

    # Permit limited new detail inside texture.
    # Restrict overshoot around high-contrast edges.
    allowance = (
        0.45
        + 1.20 * texture
        + 0.35 * edge
    )

    allowance *= (
        1.0
        - 0.65 * _smooth(
            55.0,
            155.0,
            local_range,
        )
    )

    max_delta = (
        1.0
        + 0.19 * local_range
        + 2.5 * texture
    )

    max_delta = np.minimum(
        max_delta,
        16.0,
    )

    delta = np.clip(
        delta,
        -max_delta,
        max_delta,
    )

    reconstructed = np.minimum(
        np.maximum(
            ref + delta,
            local_min - allowance,
        ),
        local_max + allowance,
    )

    final_delta = reconstructed - ref

    return _apply_luminance_delta(
        reference,
        final_delta,
    )


def fuse_details(
    reference: np.ndarray,
    neural: np.ndarray,
    faces: list,
    strength: float = DETAIL_STRENGTH,
) -> np.ndarray:
    """
    Strip-based reconstruction to avoid full-resolution
    floating-point RGB buffers.
    """

    height, width = reference.shape[:2]

    if neural.shape != (height, width):
        raise EnhanceError(
            "Neural and reference dimensions do not match."
        )

    output = np.empty_like(reference)

    for y0 in range(0, height, STRIP_HEIGHT):
        y1 = min(
            height,
            y0 + STRIP_HEIGHT,
        )

        p0 = max(
            0,
            y0 - STRIP_PADDING,
        )

        p1 = min(
            height,
            y1 + STRIP_PADDING,
        )

        fused = _fuse_strip(
            reference=reference[p0:p1],
            neural=neural[p0:p1],
            faces=faces,
            offset_y=p0,
            strength=strength,
        )

        output[y0:y1] = fused[
            y0 - p0:y1 - p0
        ]

        del fused

    return output


# ============================================================
# Colour verification
# ============================================================

def colour_reference(
    image: np.ndarray,
) -> np.ndarray:
    height, width = image.shape[:2]

    scale = min(
        1.0,
        512.0 / max(width, height),
    )

    return cv2.resize(
        image,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def colour_metrics(
    image: np.ndarray,
    reference: np.ndarray,
) -> dict:
    preview = cv2.resize(
        image,
        (
            reference.shape[1],
            reference.shape[0],
        ),
        interpolation=cv2.INTER_AREA,
    )

    source = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2YCrCb,
    ).astype(np.float32)

    result = cv2.cvtColor(
        preview,
        cv2.COLOR_BGR2YCrCb,
    ).astype(np.float32)

    difference = result - source

    chroma_error = np.sqrt(
        difference[:, :, 1] ** 2
        + difference[:, :, 2] ** 2
    )

    brightness_error = float(
        np.mean(difference[:, :, 0])
    )

    return {
        "mean_chroma_error": float(
            np.mean(chroma_error)
        ),
        "p95_chroma_error": float(
            np.percentile(chroma_error, 95)
        ),
        "brightness_shift": brightness_error,
        "mean_luma_error": float(
            np.mean(
                np.abs(difference[:, :, 0])
            )
        ),
    }


def colour_ok(metrics: dict) -> bool:
    return (
        metrics["mean_chroma_error"] <= 2.0
        and metrics["p95_chroma_error"] <= 5.0
        and abs(metrics["brightness_shift"]) <= 1.25
        and metrics["mean_luma_error"] <= 4.0
    )


# ============================================================
# Structural sharpness verification
# ============================================================

def _verification_gradient(
    image: np.ndarray,
    sigma: float,
):
    softened = _blur(
        image.astype(np.float32),
        sigma,
    )

    return _gradient(softened)


def quality_metrics(
    candidate: np.ndarray,
    baseline: np.ndarray,
) -> dict:
    """
    Compare candidate against the untreated Lanczos baseline.

    Sharpness is evaluated at the same original-image edges.

    1. Fine-scale projected gradient:
       candidate gradients aligned with original edges.

    2. Acutance:
       fine-scale edge response divided by broader-scale
       edge response.

    Random noise is discouraged by prefiltering, selecting
    edges from the reference only and rejecting gradients
    pointing in unrelated directions.

    This is not a perceptual ground-truth fidelity measurement.
    """

    candidate_gray = _gray(candidate)

    baseline_gray = _gray(baseline)

    if candidate_gray.shape != baseline_gray.shape:
        raise EnhanceError(
            "Quality comparison dimensions do not match."
        )

    height, width = baseline_gray.shape

    reference_fine_sum = 0.0

    candidate_fine_sum = 0.0

    reference_broad_sum = 0.0

    candidate_broad_sum = 0.0

    edge_pixels = 0

    for y0 in range(0, height, STRIP_HEIGHT):
        y1 = min(
            height,
            y0 + STRIP_HEIGHT,
        )

        p0 = max(0, y0 - 12)

        p1 = min(height, y1 + 12)

        ref = baseline_gray[p0:p1]

        test = candidate_gray[p0:p1]

        section = slice(
            y0 - p0,
            y1 - p0,
        )

        rfx, rfy = _verification_gradient(
            ref,
            0.90,
        )

        cfx, cfy = _verification_gradient(
            test,
            0.90,
        )

        rbx, rby = _verification_gradient(
            ref,
            2.20,
        )

        cbx, cby = _verification_gradient(
            test,
            2.20,
        )

        rfx = rfx[section]
        rfy = rfy[section]

        cfx = cfx[section]
        cfy = cfy[section]

        rbx = rbx[section]
        rby = rby[section]

        cbx = cbx[section]
        cby = cby[section]

        ref_fine = cv2.magnitude(
            rfx,
            rfy,
        )

        ref_broad = cv2.magnitude(
            rbx,
            rby,
        )

        # Select genuine reference-supported edges.
        mask = (
            (ref_fine >= 2.5)
            & (ref_broad >= 1.20)
            & (ref_fine <= 90.0)
        )

        # Exclude the outer image border.
        if width > 12:
            mask[:, :5] = False
            mask[:, -5:] = False

        if y0 == 0:
            mask[:5] = False

        if y1 == height:
            mask[-5:] = False

        count = int(
            np.count_nonzero(mask)
        )

        if count == 0:
            continue

        ref_f = ref_fine[mask]

        ref_b = ref_broad[mask]

        # Only count candidate gradient energy in the
        # direction of the original edge.
        cand_f = (
            cfx[mask] * rfx[mask]
            + cfy[mask] * rfy[mask]
        ) / np.maximum(ref_f, 1e-5)

        cand_b = (
            cbx[mask] * rbx[mask]
            + cby[mask] * rby[mask]
        ) / np.maximum(ref_b, 1e-5)

        # Prevent a few extreme responses from dominating.
        cand_f = np.clip(
            cand_f,
            0.0,
            ref_f * 1.75,
        )

        cand_b = np.clip(
            cand_b,
            0.0,
            ref_b * 1.75,
        )

        reference_fine_sum += float(
            np.sum(ref_f, dtype=np.float64)
        )

        candidate_fine_sum += float(
            np.sum(cand_f, dtype=np.float64)
        )

        reference_broad_sum += float(
            np.sum(ref_b, dtype=np.float64)
        )

        candidate_broad_sum += float(
            np.sum(cand_b, dtype=np.float64)
        )

        edge_pixels += count

    if (
        edge_pixels < MIN_EDGE_PIXELS
        or reference_fine_sum <= 0.0
        or reference_broad_sum <= 0.0
    ):
        raise EnhanceError(
            "The photograph does not contain enough measurable "
            "edge information for reliable sharpness verification."
        )

    baseline_edge = (
        reference_fine_sum / edge_pixels
    )

    candidate_edge = (
        candidate_fine_sum / edge_pixels
    )

    baseline_acutance = (
        reference_fine_sum
        / max(reference_broad_sum, 1e-6)
    )

    candidate_acutance = (
        candidate_fine_sum
        / max(candidate_broad_sum, 1e-6)
    )

    edge_gain = (
        candidate_edge
        / max(baseline_edge, 1e-6)
    )

    acutance_gain = (
        candidate_acutance
        / max(baseline_acutance, 1e-6)
    )

    return {
        "edge_pixels": edge_pixels,
        "baseline_edge": float(baseline_edge),
        "candidate_edge": float(candidate_edge),
        "edge_gain": float(edge_gain),
        "baseline_acutance": float(
            baseline_acutance
        ),
        "candidate_acutance": float(
            candidate_acutance
        ),
        "acutance_gain": float(acutance_gain),
        "edge_gain_percent": float(
            (edge_gain - 1.0) * 100.0
        ),
        "acutance_gain_percent": float(
            (acutance_gain - 1.0) * 100.0
        ),
    }


def sharpness_ok(metrics: dict) -> bool:
    return (
        math.isfinite(metrics["edge_gain"])
        and math.isfinite(
            metrics["acutance_gain"]
        )
        and metrics["edge_pixels"] >= MIN_EDGE_PIXELS
        and metrics["edge_gain"] >= MIN_EDGE_GAIN
        and metrics["acutance_gain"] >= MIN_ACUTANCE_GAIN
    )


def log_metrics(
    stage: str,
    metrics: dict,
) -> None:
    log.info(
        "SR_QUALITY stage=%s "
        "edge_pixels=%d "
        "baseline_edge=%.5f "
        "candidate_edge=%.5f "
        "edge_gain=%.3f%% "
        "baseline_acutance=%.5f "
        "candidate_acutance=%.5f "
        "acutance_gain=%.3f%% "
        "passed=%s",
        stage,
        metrics["edge_pixels"],
        metrics["baseline_edge"],
        metrics["candidate_edge"],
        metrics["edge_gain_percent"],
        metrics["baseline_acutance"],
        metrics["candidate_acutance"],
        metrics["acutance_gain_percent"],
        sharpness_ok(metrics),
    )


# ============================================================
# Fine photographic grain
# ============================================================

def add_fine_grain(
    image: np.ndarray,
) -> None:
    """
    Restrained monochromatic grain.

    Applied after the clean reconstruction has independently
    passed structural sharpness verification.
    """

    if GRAIN <= 0.0:
        return

    rng = np.random.default_rng(3719)

    for y0 in range(0, image.shape[0], 96):
        strip = image[y0:y0 + 96]

        luminance = _gray(strip).astype(
            np.float32
        )

        noise = rng.standard_normal(
            luminance.shape,
            dtype=np.float32,
        )

        # Faint grain primarily in the midtones.
        exposure = (
            _smooth(12.0, 65.0, luminance)
            * (
                1.0
                - _smooth(
                    190.0,
                    242.0,
                    luminance,
                )
            )
        )

        delta = np.clip(
            noise * GRAIN * exposure,
            -1.75,
            1.75,
        )

        strip[:] = _apply_luminance_delta(
            strip,
            delta,
        )


# ============================================================
# JPEG Q97 4:4:4
# ============================================================

def _write_jpeg(
    image: np.ndarray,
    path: str,
) -> None:
    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    with Image.fromarray(rgb) as photo:
        photo.save(
            path,
            format="JPEG",
            quality=JPEG_QUALITY,
            subsampling=JPEG_SUBSAMPLING,
            optimize=False,
            progressive=False,
        )

    del rgb


def _validate_jpeg_header(
    path: str,
    width: int,
    height: int,
) -> None:
    with Image.open(path) as check:
        if check.format != "JPEG":
            raise EnhanceError(
                "The encoded file is not a valid JPEG."
            )

        if check.size != (width, height):
            raise EnhanceError(
                "The JPEG dimensions do not match "
                "the requested output."
            )

        if JpegImagePlugin.get_sampling(check) != 0:
            raise EnhanceError(
                "JPEG 4:4:4 verification failed."
            )

        check.verify()


def save_jpeg(
    image: np.ndarray,
    output_path: str,
) -> tuple[int, int]:
    """
    Atomic fixed-quality export.

    This function retains the signature required by the
    repository's Docker build verification.
    """

    path = Path(output_path)

    if path.suffix.lower() not in (".jpg", ".jpeg"):
        raise EnhanceError(
            "High-resolution output requires a JPEG filename."
        )

    temporary = str(path) + ".part"

    try:
        _write_jpeg(
            image,
            temporary,
        )

        _validate_jpeg_header(
            temporary,
            image.shape[1],
            image.shape[0],
        )

        os.replace(
            temporary,
            str(path),
        )

        return (
            JPEG_QUALITY,
            path.stat().st_size,
        )

    finally:
        try:
            Path(temporary).unlink(
                missing_ok=True
            )

        except OSError:
            log.warning(
                "JPEG_TEMP_CLEANUP_FAILED path=%s",
                temporary,
            )


def encoded_lanczos_baseline(
    baseline: np.ndarray,
) -> np.ndarray:
    """
    Encode and decode the plain Lanczos baseline using the
    exact same JPEG quality and sampling as the candidate.
    """

    import io

    buffer = io.BytesIO()

    try:
        rgb = cv2.cvtColor(
            baseline,
            cv2.COLOR_BGR2RGB,
        )

        with Image.fromarray(rgb) as photo:
            photo.save(
                buffer,
                format="JPEG",
                quality=JPEG_QUALITY,
                subsampling=JPEG_SUBSAMPLING,
                optimize=False,
                progressive=False,
            )

        del rgb

        encoded = np.frombuffer(
            buffer.getvalue(),
            dtype=np.uint8,
        )

        decoded = cv2.imdecode(
            encoded,
            cv2.IMREAD_COLOR,
        )

        if decoded is None:
            raise EnhanceError(
                "The Lanczos comparison JPEG "
                "could not be decoded."
            )

        return _gray(decoded)

    finally:
        buffer.close()


# ============================================================
# Main reconstruction
# ============================================================

def enhance_super_resolution(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    *,
    is_jpeg: bool = True,
    orientation: int = 1,
) -> tuple[np.ndarray, dict]:
    """
    Full photographic reconstruction.

    image is the unrotated decoded BGR input. JPEG deblocking
    is performed before EXIF orientation so the native JPEG
    block grid remains correctly aligned.
    """

    if (
        image is None
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
    ):
        raise EnhanceError(
            "Invalid image supplied for super-resolution."
        )

    with _INFERENCE_LOCK:
        return _enhance_locked(
            image=image,
            target_width=target_width,
            target_height=target_height,
            is_jpeg=is_jpeg,
            orientation=orientation,
        )


def apply_orientation(
    image: np.ndarray,
    orientation: int,
) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(image, 1)

    if orientation == 3:
        return cv2.rotate(
            image,
            cv2.ROTATE_180,
        )

    if orientation == 4:
        return cv2.flip(image, 0)

    if orientation == 5:
        return cv2.transpose(image)

    if orientation == 6:
        return cv2.rotate(
            image,
            cv2.ROTATE_90_CLOCKWISE,
        )

    if orientation == 7:
        return cv2.flip(
            cv2.transpose(image),
            -1,
        )

    if orientation == 8:
        return cv2.rotate(
            image,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        )

    return image


def _enhance_locked(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    is_jpeg: bool,
    orientation: int,
) -> tuple[np.ndarray, dict]:
    # --------------------------------------------------------
    # Step 1: Native JPEG correction
    # --------------------------------------------------------

    if is_jpeg:
        log.info("SR_STAGE native_jpeg_deblocking")

        cleaned = deblock_jpeg(image)

    else:
        cleaned = image.copy()

    cleaned = apply_orientation(
        cleaned,
        orientation,
    )

    original = apply_orientation(
        image,
        orientation,
    )

    height, width = original.shape[:2]

    # --------------------------------------------------------
    # Step 2: Unmodified Lanczos reference
    # --------------------------------------------------------

    log.info("SR_STAGE lanczos_baseline")

    baseline = _resize(
        original,
        target_width,
        target_height,
    )

    baseline_gray = _gray(baseline)

    colour_anchor = colour_reference(
        baseline
    )

    # Matching JPEG comparison prevents the baseline from
    # receiving a compression advantage or disadvantage.
    encoded_baseline_gray = (
        encoded_lanczos_baseline(baseline)
    )

    del baseline

    gc.collect()

    # --------------------------------------------------------
    # Step 3: Face regions
    # --------------------------------------------------------

    faces = detect_faces(
        cleaned,
        target_width,
        target_height,
    )

    log.info(
        "SR_STAGE face_analysis detected=%d",
        len(faces),
    )

    # --------------------------------------------------------
    # Step 4: Mandatory neural inference
    # --------------------------------------------------------

    log.info("SR_STAGE neural_super_resolution")

    neural = reconstruct(
        image=cleaned,
        target_width=target_width,
        target_height=target_height,
        denoise_strength=0.20,
    )

    # --------------------------------------------------------
    # Step 5: Clean photographic colour reference
    # --------------------------------------------------------

    reference = _resize(
        cleaned,
        target_width,
        target_height,
    )

    del cleaned

    gc.collect()

    # --------------------------------------------------------
    # Step 6: Frequency reconstruction with bounded retries
    # --------------------------------------------------------

    strengths = (
        DETAIL_STRENGTH,
        min(1.30, DETAIL_STRENGTH * 1.16),
        min(1.42, DETAIL_STRENGTH * 1.35),
    )

    selected = None

    selected_metrics = None

    selected_colour = None

    selected_strength = None

    selected_attempt = None

    tested_strengths = set()

    for attempt, strength in enumerate(
        strengths,
        start=1,
    ):
        strength = round(
            float(strength),
            4,
        )

        if strength in tested_strengths:
            continue

        tested_strengths.add(strength)

        log.info(
            "SR_STAGE frequency_reconstruction "
            "attempt=%d strength=%.4f",
            attempt,
            strength,
        )

        candidate = fuse_details(
            reference=reference,
            neural=neural,
            faces=faces,
            strength=strength,
        )

        metrics = quality_metrics(
            candidate,
            baseline_gray,
        )

        log_metrics(
            f"clean_attempt_{attempt}",
            metrics,
        )

        colour = colour_metrics(
            candidate,
            colour_anchor,
        )

        log.info(
            "SR_COLOUR attempt=%d metrics=%s",
            attempt,
            colour,
        )

        if (
            sharpness_ok(metrics)
            and colour_ok(colour)
        ):
            selected = candidate

            selected_metrics = metrics

            selected_colour = colour

            selected_strength = strength

            selected_attempt = attempt

            break

        del candidate

        gc.collect()

    del reference

    del neural

    gc.collect()

    if selected is None:
        raise EnhanceError(
            "Neural reconstruction did not achieve a "
            "reliable structural sharpness improvement "
            "over the plain Lanczos reference without "
            "exceeding the colour protection limits. "
            "The result was rejected."
        )

    # --------------------------------------------------------
    # Step 7: Restrained grain
    # --------------------------------------------------------

    log.info(
        "SR_STAGE fine_grain strength=%.3f",
        GRAIN,
    )

    add_fine_grain(
        selected
    )

    metadata = {
        "engine": ENGINE,
        "neural": True,
        "faces": len(faces),
        "face_regions": faces,
        "restored_faces": 0,
        "original_shape": (height, width),
        "strength": selected_strength,
        "attempt": selected_attempt,
        "jpeg_deblocked": bool(is_jpeg),
        "grain": GRAIN,
        "clean_metrics": selected_metrics,
        "clean_colour": selected_colour,
        "baseline_gray": baseline_gray,
        "encoded_baseline_gray": encoded_baseline_gray,
        "colour_anchor": colour_anchor,
    }

    return selected, metadata
