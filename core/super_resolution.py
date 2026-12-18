"""
Resource-aware photographic super-resolution.

Processing:
- ONNX Runtime CPU inference when available
- Overlapping native-resolution neural tiles
- Original luminance and chroma reference
- OpenCV NLM luminance fallback
- Two-step Lanczos fallback
- Regional frequency separation
- Conservative highlight and edge protection
- Optional aligned GFPGAN ONNX face restoration
- Original/reference/output quality measurements
- Single-generation JPEG encoding
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time

from pathlib import Path

import cv2
import numpy as np
import psutil

from PIL import Image, JpegImagePlugin

from core.base import EnhanceError


log = logging.getLogger(__name__)

MIB = 1024 * 1024


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


ENGINE = os.getenv(
    "SR_ENGINE",
    "auto",
).strip().lower()

if ENGINE not in ("auto", "onnx", "opencv"):
    ENGINE = "auto"


MODEL_PATH = Path(
    os.getenv(
        "SR_ONNX_MODEL",
        "/app/sr_weights/realesr-general-x4v3.onnx",
    )
)

FACE_MODEL_PATH = Path(
    os.getenv(
        "SR_FACE_MODEL",
        "/app/sr_weights/gfpgan.onnx",
    )
)

YUNET_PATH = Path(
    os.getenv(
        "SR_FACE_DETECTOR",
        "/app/sr_weights/yunet.onnx",
    )
)

FACE_MODE = os.getenv(
    "SR_FACE_RESTORE",
    "auto",
).strip().lower()

TILE_SIZE = max(
    32,
    min(192, _int("SR_TILE_SIZE", 80)),
)

TILE_PADDING = max(
    36,
    min(64, _int("SR_TILE_PADDING", 40)),
)

TILE_BLEND = max(
    2,
    min(12, _int("SR_TILE_BLEND", 6)),
)

JPEG_QUALITY = max(
    95,
    min(100, _int("SR_JPEG_QUALITY", 96)),
)

DETAIL_STRENGTH = float(
    np.clip(
        _float("SR_DETAIL_STRENGTH", 0.60),
        0.20,
        1.00,
    )
)

GRAIN = float(
    np.clip(
        _float("SR_GRAIN", 0.22),
        0.0,
        0.60,
    )
)

CPU_THREADS = max(
    1,
    min(4, _int("SR_CPU_THREADS", 1)),
)

MEMORY_LIMIT_MB = max(
    256,
    _int("SR_MEMORY_LIMIT_MB", 512),
)

MAX_INPUT_PIXELS = max(
    1_000_000,
    _int("SR_MAX_NATIVE_PIXELS", 8_000_000),
)

MAX_OUTPUT_PIXELS = max(
    1_000_000,
    _int("SR_MAX_OUTPUT_PIXELS", 15_000_000),
)

FACE_MIN_FREE_MB = max(
    650,
    _int("SR_FACE_MIN_FREE_MB", 900),
)

MODEL_MIN_FREE_MB = max(
    100,
    _int("SR_MODEL_MIN_FREE_MB", 155),
)

QUALITY_REGIONS = max(
    2,
    min(12, _int("SR_QUALITY_REGIONS", 6)),
)

cv2.setNumThreads(CPU_THREADS)


def _clip(value):
    return np.clip(
        value,
        0.0,
        1.0,
    )


def _smooth(low, high, value):
    x = _clip(
        (value - low)
        / max(high - low, 1e-6)
    )

    return x * x * (3.0 - 2.0 * x)


def _blur(image, sigma):
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def _u8(image):
    return np.clip(
        np.rint(image),
        0,
        255,
    ).astype(np.uint8)


def _gray(image):
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def _read_number(path):
    try:
        value = Path(path).read_text().strip()

        if value == "max":
            return None

        return int(value)

    except (OSError, ValueError):
        return None


def available_memory_mb() -> float:
    """
    Prefer cgroup memory accounting because host-wide
    available memory may exceed the container allowance.
    """

    host_available = (
        psutil.virtual_memory().available / MIB
    )

    configured_limit = MEMORY_LIMIT_MB * MIB

    pairs = [
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
        ),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ]

    for limit_file, usage_file in pairs:
        usage = _read_number(usage_file)
        limit = _read_number(limit_file)

        if usage is not None:
            effective_limit = min(
                configured_limit,
                limit if limit else configured_limit,
            )

            return max(
                0.0,
                min(
                    host_available,
                    (effective_limit - usage) / MIB,
                ),
            )

    process = psutil.Process()

    rss = process.memory_info().rss

    try:
        parent = process.parent()

        if parent:
            rss += parent.memory_info().rss

    except psutil.Error:
        pass

    return max(
        0.0,
        min(
            host_available,
            (configured_limit - rss) / MIB,
        ),
    )


def check_budget(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> None:
    source_pixels = width * height
    target_pixels = target_width * target_height

    if source_pixels > MAX_INPUT_PIXELS:
        raise EnhanceError(
            "The original image exceeds the safe native "
            "processing limit for this server. "
            "Please upload a smaller original."
        )

    if target_pixels > MAX_OUTPUT_PIXELS:
        raise EnhanceError(
            "The requested resolution exceeds this server's "
            "safe output pixel budget. "
            "The image was not silently reduced."
        )

    expected_mb = (
        source_pixels * 4
        + target_pixels * 10
    ) / MIB + 52

    available = available_memory_mb()

    log.info(
        "SR_MEMORY_CHECK input=%dx%d target=%dx%d "
        "available=%.1fMB estimated=%.1fMB",
        width,
        height,
        target_width,
        target_height,
        available,
        expected_mb,
    )

    if available < expected_mb:
        raise EnhanceError(
            "Insufficient available server memory for a "
            "full-resolution result. Please retry later."
        )


def _session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    )

    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def estimate_noise(image: np.ndarray) -> float:
    height, width = image.shape[:2]

    estimates = []

    for fy in (0.20, 0.50, 0.80):
        for fx in (0.20, 0.50, 0.80):
            x = max(
                0,
                min(
                    width - 160,
                    int(width * fx) - 80,
                ),
            )

            y = max(
                0,
                min(
                    height - 160,
                    int(height * fy) - 80,
                ),
            )

            patch = image[
                y:y + 160,
                x:x + 160,
            ]

            if min(patch.shape[:2]) < 8:
                continue

            gray = _gray(patch).astype(
                np.float32
            )

            base = _blur(gray, 1.4)

            gx = cv2.Sobel(
                base,
                cv2.CV_32F,
                1,
                0,
            )

            gy = cv2.Sobel(
                base,
                cv2.CV_32F,
                0,
                1,
            )

            magnitude = cv2.magnitude(
                gx,
                gy,
            )

            flat = magnitude <= np.percentile(
                magnitude,
                30,
            )

            lap = cv2.Laplacian(
                gray,
                cv2.CV_32F,
            )

            values = lap[flat]

            if values.size < 32:
                continue

            deviation = np.median(
                np.abs(
                    values - np.median(values)
                )
            )

            estimates.append(
                float(
                    deviation
                    / (0.67448975 * math.sqrt(20.0))
                )
            )

    if not estimates:
        return 1.0

    return float(
        np.clip(
            np.percentile(estimates, 40),
            0.0,
            25.0,
        )
    )


def _infer_tile(session, tile: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(
        tile,
        cv2.COLOR_BGR2RGB,
    )

    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None],
        dtype=np.float32,
    )

    tensor *= 1.0 / 255.0

    input_name = session.get_inputs()[0].name

    result = session.run(
        None,
        {input_name: tensor},
    )[0]

    height, width = tile.shape[:2]

    expected = (
        1,
        3,
        height * 4,
        width * 4,
    )

    if tuple(result.shape) != expected:
        raise EnhanceError(
            "The ONNX model returned an unexpected output shape."
        )

    if not np.isfinite(result).all():
        raise EnhanceError(
            "The ONNX model returned invalid pixel values."
        )

    # Model output is RGB, not BGR.
    y = (
        result[0, 0] * 0.299
        + result[0, 1] * 0.587
        + result[0, 2] * 0.114
    )

    return _u8(
        y * 255.0
    )


def _opencv_luminance(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    noise: float,
) -> np.ndarray:
    """
    Low-strength luminance-only denoising followed by
    two-step Lanczos interpolation.
    """

    gray = _gray(image)

    height, width = gray.shape

    strength = float(
        np.clip(
            noise * 0.32,
            0.8,
            3.0,
        )
    )

    if noise > 0.7:
        clean = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=strength,
            templateWindowSize=7,
            searchWindowSize=13,
        )

        gray = cv2.addWeighted(
            gray,
            0.72,
            clean,
            0.28,
            0.0,
        )

        del clean

    if (
        target_width <= width
        or target_height <= height
    ):
        return cv2.resize(
            gray,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    middle_width = max(
        width,
        int(round(
            math.sqrt(width * target_width)
        )),
    )

    middle_height = max(
        height,
        int(round(
            math.sqrt(height * target_height)
        )),
    )

    intermediate = cv2.resize(
        gray,
        (middle_width, middle_height),
        interpolation=cv2.INTER_LANCZOS4,
    )

    result = cv2.resize(
        intermediate,
        (target_width, target_height),
        interpolation=cv2.INTER_LANCZOS4,
    )

    del intermediate

    return result


def _fade(
    length: int,
    fade: int,
    start_edge: bool,
    end_edge: bool,
) -> np.ndarray:
    weights = np.ones(
        length,
        dtype=np.float32,
    )

    fade = min(
        fade,
        length // 2,
    )

    if fade <= 0:
        return weights

    ramp = np.linspace(
        0.0,
        1.0,
        fade + 2,
        dtype=np.float32,
    )[1:-1]

    ramp = (
        0.5 - 0.5 * np.cos(np.pi * ramp)
    )

    if not start_edge:
        weights[:fade] = ramp

    if not end_edge:
        weights[-fade:] = ramp[::-1]

    return weights


def _onnx_reconstruct(
    session,
    image: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """
    Native-input tiled inference.

    A moving output strip is used instead of two full-frame
    float32 accumulation buffers.
    """

    height, width = image.shape[:2]

    scale_x = target_width / width
    scale_y = target_height / height

    output = np.empty(
        (target_height, target_width),
        dtype=np.uint8,
    )

    carry_sum = None
    carry_weight = None
    carry_start = 0

    count = 0

    started = time.monotonic()

    for y in range(0, height, TILE_SIZE):
        bottom = min(
            height,
            y + TILE_SIZE,
        )

        blend_top = max(
            0,
            y - TILE_BLEND,
        )

        blend_bottom = min(
            height,
            bottom + TILE_BLEND,
        )

        output_top = round(
            blend_top * scale_y
        )

        output_bottom = round(
            blend_bottom * scale_y
        )

        strip_height = (
            output_bottom - output_top
        )

        strip_sum = np.zeros(
            (strip_height, target_width),
            dtype=np.float32,
        )

        strip_weight = np.zeros_like(
            strip_sum
        )

        if carry_sum is not None:
            offset = (
                carry_start - output_top
            )

            if offset < 0:
                raise EnhanceError(
                    "Invalid neural tile overlap."
                )

            end = offset + carry_sum.shape[0]

            strip_sum[offset:end] += carry_sum
            strip_weight[offset:end] += carry_weight

            carry_sum = None
            carry_weight = None

        for x in range(0, width, TILE_SIZE):
            right = min(
                width,
                x + TILE_SIZE,
            )

            blend_left = max(
                0,
                x - TILE_BLEND,
            )

            blend_right = min(
                width,
                right + TILE_BLEND,
            )

            read_left = max(
                0,
                blend_left - TILE_PADDING,
            )

            read_top = max(
                0,
                blend_top - TILE_PADDING,
            )

            read_right = min(
                width,
                blend_right + TILE_PADDING,
            )

            read_bottom = min(
                height,
                blend_bottom + TILE_PADDING,
            )

            tile = np.ascontiguousarray(
                image[
                    read_top:read_bottom,
                    read_left:read_right,
                ]
            )

            prediction = _infer_tile(
                session,
                tile,
            )

            output_left = round(
                blend_left * scale_x
            )

            output_right = round(
                blend_right * scale_x
            )

            xs = (
                (
                    np.arange(
                        output_left,
                        output_right,
                        dtype=np.float32,
                    )
                    + 0.5
                )
                * (4.0 / scale_x)
                - 0.5
                - read_left * 4.0
            )

            ys = (
                (
                    np.arange(
                        output_top,
                        output_bottom,
                        dtype=np.float32,
                    )
                    + 0.5
                )
                * (4.0 / scale_y)
                - 0.5
                - read_top * 4.0
            )

            map_x, map_y = np.meshgrid(
                xs,
                ys,
            )

            predicted = cv2.remap(
                prediction,
                map_x,
                map_y,
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )

            wx = _fade(
                predicted.shape[1],
                max(
                    1,
                    round(
                        TILE_BLEND * 2 * scale_x
                    ),
                ),
                blend_left == 0,
                blend_right == width,
            )

            wy = _fade(
                predicted.shape[0],
                max(
                    1,
                    round(
                        TILE_BLEND * 2 * scale_y
                    ),
                ),
                blend_top == 0,
                blend_bottom == height,
            )

            weights = (
                wy[:, None] * wx[None, :]
            )

            strip_sum[
                :,
                output_left:output_right,
            ] += predicted * weights

            strip_weight[
                :,
                output_left:output_right,
            ] += weights

            count += 1

            if count % 12 == 0:
                free_mb = available_memory_mb()

                log.info(
                    "ONNX_TILE_PROGRESS completed=%d "
                    "free_memory=%.1fMB elapsed=%.2fs",
                    count,
                    free_mb,
                    time.monotonic() - started,
                )

                if free_mb < 55:
                    raise MemoryError(
                        "Memory reserve reached during inference."
                    )

            del prediction
            del predicted
            del map_x
            del map_y
            del weights
            del tile

        if bottom == height:
            safe_end = output_bottom

        else:
            safe_end = round(
                max(
                    0,
                    bottom - TILE_BLEND,
                ) * scale_y
            )

        rows = safe_end - output_top

        if rows > 0:
            accumulated = strip_sum[:rows]
            weights = strip_weight[:rows]

            if np.any(weights <= 0):
                raise EnhanceError(
                    "Incomplete neural tile coverage."
                )

            np.divide(
                accumulated,
                weights,
                out=accumulated,
            )

            output[
                output_top:safe_end
            ] = _u8(accumulated)

        if safe_end < output_bottom:
            carry_start = safe_end

            carry_sum = strip_sum[
                rows:
            ].copy()

            carry_weight = strip_weight[
                rows:
            ].copy()

        del strip_sum
        del strip_weight

    return output


def reconstruct(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    denoise_strength: float,
):
    """
    Public interface retained for core.progress_worker.
    """

    height, width = image.shape[:2]

    noise = float(denoise_strength)

    neural_allowed = (
        ENGINE in ("auto", "onnx")
        and MODEL_PATH.is_file()
        and target_width > width
        and target_height > height
        and available_memory_mb() >= MODEL_MIN_FREE_MB
    )

    if neural_allowed:
        session = None

        try:
            session = _session(
                MODEL_PATH
            )

            log.info(
                "SR_ENGINE_SELECTED engine=onnx "
                "model=%s tile=%d padding=%d blend=%d",
                MODEL_PATH.name,
                TILE_SIZE,
                TILE_PADDING,
                TILE_BLEND,
            )

            prediction = _onnx_reconstruct(
                session,
                image,
                target_width,
                target_height,
            )

            return prediction, "onnx"

        except Exception:
            log.exception(
                "ONNX_RECONSTRUCTION_FAILED "
                "fallback=opencv"
            )

        finally:
            session = None

            gc.collect()

    else:
        log.info(
            "SR_ENGINE_FALLBACK configured=%s "
            "model_installed=%s available=%.1fMB",
            ENGINE,
            MODEL_PATH.is_file(),
            available_memory_mb(),
        )

    prediction = _opencv_luminance(
        image,
        target_width,
        target_height,
        noise,
    )

    return prediction, "opencv"


def detect_faces(
    image: np.ndarray,
) -> list:
    height, width = image.shape[:2]

    factor = min(
        1.0,
        800.0 / max(height, width),
    )

    small = cv2.resize(
        image,
        (
            max(1, round(width * factor)),
            max(1, round(height * factor)),
        ),
        interpolation=cv2.INTER_AREA,
    )

    gray = _gray(small)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    if cascade.empty():
        return []

    try:
        faces = cascade.detectMultiScale(
            cv2.equalizeHist(gray),
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=(28, 28),
        )

    except cv2.error:
        return []

    result = []

    for x, y, fw, fh in faces:
        result.append(
            (
                max(0, round(x / factor)),
                max(0, round(y / factor)),
                max(1, round(fw / factor)),
                max(1, round(fh / factor)),
            )
        )

    return sorted(
        result,
        key=lambda item: item[2] * item[3],
        reverse=True,
    )[:8]


def _skin_mask(reference):
    ycrcb = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2YCrCb,
    )

    cr = ycrcb[..., 1].astype(
        np.float32
    )

    cb = ycrcb[..., 2].astype(
        np.float32
    )

    skin = (
        _smooth(128, 140, cr)
        * (1.0 - _smooth(170, 187, cr))
        * _smooth(74, 88, cb)
        * (1.0 - _smooth(126, 142, cb))
    )

    return _blur(
        skin,
        1.4,
    )


def _face_mask(
    shape,
    faces,
    offset_x,
    offset_y,
):
    height, width = shape

    mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    for x, y, fw, fh in faces:
        cx = x + fw * 0.5 - offset_x
        cy = y + fh * 0.5 - offset_y

        rx = max(
            1.0,
            fw * 0.60,
        )

        ry = max(
            1.0,
            fh * 0.67,
        )

        if (
            cx + rx < 0
            or cy + ry < 0
            or cx - rx >= width
            or cy - ry >= height
        ):
            continue

        xx = (
            np.arange(
                width,
                dtype=np.float32,
            ) - cx
        ) / rx

        yy = (
            np.arange(
                height,
                dtype=np.float32,
            ) - cy
        ) / ry

        distance = (
            yy[:, None] ** 2
            + xx[None, :] ** 2
        )

        weight = (
            1.0 - _smooth(
                0.40,
                1.0,
                distance,
            )
        )

        np.maximum(
            mask,
            weight,
            out=mask,
        )

    return mask


def _detail_tile(
    reference,
    prediction,
    noise,
    strength,
    neural,
    faces,
    offset_x,
    offset_y,
):
    y = _gray(reference).astype(
        np.float32
    )

    predicted = prediction.astype(
        np.float32
    )

    original_fine = (
        y - _blur(y, 0.92)
    )

    original_mid = (
        _blur(y, 0.92)
        - _blur(y, 2.6)
    )

    predicted_high = (
        predicted
        - _blur(predicted, 1.65)
    )

    original_high = (
        y - _blur(y, 1.65)
    )

    gx = cv2.Sobel(
        y,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gy = cv2.Sobel(
        y,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    magnitude = (
        cv2.magnitude(gx, gy)
        / 8.0
    )

    structure = _smooth(
        max(0.6, noise * 0.18),
        max(4.5, noise * 0.85),
        magnitude,
    )

    structure = _blur(
        structure,
        0.75,
    )

    skin = _skin_mask(
        reference
    )

    face = _face_mask(
        y.shape,
        faces,
        offset_x,
        offset_y,
    )

    skin = np.maximum(
        skin * (0.25 + face * 0.75),
        face * 0.40,
    )

    # Texture and small reflective detail are detected from
    # local image structure, not from a global image category.
    local_mean = _blur(y, 2.0)

    local_variance = np.maximum(
        0.0,
        _blur(y * y, 2.0)
        - local_mean * local_mean,
    )

    texture = _smooth(
        2.5,
        18.0,
        np.sqrt(local_variance),
    )

    reflective = (
        _smooth(145.0, 220.0, y)
        * _smooth(
            1.5,
            14.0,
            np.maximum(
                original_high,
                0.0,
            ),
        )
    )

    threshold = max(
        0.45,
        noise * 0.20,
    )

    fine_gate = _smooth(
        threshold,
        threshold * 2.0 + 0.85,
        np.abs(original_fine),
    )

    mid_gate = _smooth(
        threshold * 0.8,
        threshold * 2.2 + 1.0,
        np.abs(original_mid),
    )

    # Never blindly substitute the neural luminance.
    # Only add high-frequency information that is consistent
    # with the original edges.
    residual = (
        predicted_high - original_high
    )

    agreement = (
        predicted_high * original_high
        >= 0.0
    )

    preserves_texture = (
        np.abs(predicted_high)
        >= np.abs(original_high) * 0.92
    )

    confidence = (
        agreement.astype(np.float32)
        * preserves_texture.astype(np.float32)
    )

    predicted_delta = np.clip(
        residual,
        -9.0,
        9.0,
    )

    predicted_delta *= (
        confidence
        * structure
        * (0.35 if neural else 0.14)
    )

    # Preserve low-frequency denoising benefits in flat areas.
    # Do not allow a large brightness or texture replacement.
    low_cleanup = np.clip(
        _blur(predicted - y, 1.4),
        -1.0,
        1.0,
    )

    low_cleanup *= (
        0.22
        * (1.0 - structure)
        * min(1.0, noise / 5.0)
    )

    # Stronger detail response for structured fabric, hair,
    # ornamentation and small reflective material.
    regional = (
        0.65
        + texture * 0.40
        + structure * 0.25
        + reflective * 0.15
    )

    # Gentler treatment of facial skin.
    regional *= (
        1.0
        - skin * (
            0.50 - 0.20 * structure
        )
    )

    edge_guard = (
        1.0
        - 0.72 * _smooth(
            20.0,
            55.0,
            magnitude,
        )
    )

    highlight_guard = (
        1.0
        - _smooth(
            226.0,
            253.0,
            y,
        )
    )

    shadow_guard = _smooth(
        4.0,
        26.0,
        y,
    )

    detail = (
        0.73 * original_fine * fine_gate
        + 0.28 * original_mid * mid_gate
    )

    detail *= (
        strength
        * regional
        * edge_guard
        * shadow_guard
        * highlight_guard
    )

    detail += (
        predicted_delta
        * highlight_guard
        * (1.0 - 0.38 * skin)
    )

    detail += low_cleanup

    limit = (
        2.2
        + 4.8 * structure
        + 1.3 * reflective
        - 0.9 * skin
    )

    detail = np.clip(
        detail,
        -limit,
        limit,
    )

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    local_min = cv2.erode(
        y,
        kernel,
    )

    local_max = cv2.dilate(
        y,
        kernel,
    )

    candidate = np.clip(
        y + detail,
        local_min - 0.35,
        local_max + 0.35,
    )

    difference = (
        candidate - y
    )

    output = reference.astype(
        np.float32
    )

    positive = (
        255.0 - output.max(axis=2)
    )

    negative = output.min(
        axis=2
    )

    difference = np.clip(
        difference,
        -negative,
        positive,
    )

    output += difference[..., None]

    return _u8(output)


def fuse_details(
    image: np.ndarray,
    predicted_y: np.ndarray,
    target_width: int,
    target_height: int,
    noise: float,
    *,
    engine: str = "opencv",
    strength: float = DETAIL_STRENGTH,
    faces: list | None = None,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """
    Public detail-fusion hook retained for live progress.
    """

    if reference is None:
        reference = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_LANCZOS4,
        )

    output = np.empty_like(
        reference
    )

    regions = faces or []

    tile_size = 320
    overlap = 18

    for y in range(
        0,
        target_height,
        tile_size,
    ):
        bottom = min(
            target_height,
            y + tile_size,
        )

        for x in range(
            0,
            target_width,
            tile_size,
        ):
            right = min(
                target_width,
                x + tile_size,
            )

            x0 = max(
                0,
                x - overlap,
            )

            y0 = max(
                0,
                y - overlap,
            )

            x1 = min(
                target_width,
                right + overlap,
            )

            y1 = min(
                target_height,
                bottom + overlap,
            )

            processed = _detail_tile(
                reference[
                    y0:y1,
                    x0:x1,
                ],
                predicted_y[
                    y0:y1,
                    x0:x1,
                ],
                noise,
                strength,
                engine == "onnx",
                regions,
                x0,
                y0,
            )

            left = x - x0
            top = y - y0

            output[
                y:bottom,
                x:right,
            ] = processed[
                top:top + bottom - y,
                left:left + right - x,
            ]

            del processed

    return output


def restore_faces(
    image: np.ndarray,
) -> int:
    """
    Optional restoration for compatible GFPGAN ONNX exports.

    Required model contract:
    - Input: NCHW RGB float32, [-1, 1]
    - Input size: 512 x 512
    - Output: NCHW RGB float32, [-1, 1]

    YuNet provides five facial landmarks for alignment.
    The effect is restricted to a feathered facial mask.
    """

    if FACE_MODE == "off":
        return 0

    if (
        not FACE_MODEL_PATH.is_file()
        or not YUNET_PATH.is_file()
    ):
        log.info(
            "FACE_RESTORE_SKIPPED reason=model_not_installed"
        )

        return 0

    free_mb = available_memory_mb()

    if free_mb < FACE_MIN_FREE_MB:
        log.info(
            "FACE_RESTORE_SKIPPED reason=memory "
            "available=%.1fMB required=%dMB",
            free_mb,
            FACE_MIN_FREE_MB,
        )

        return 0

    session = None
    detector = None
    restored_count = 0

    try:
        height, width = image.shape[:2]

        scale = min(
            1.0,
            960.0 / max(height, width),
        )

        detect_width = max(
            32,
            round(width * scale),
        )

        detect_height = max(
            32,
            round(height * scale),
        )

        small = cv2.resize(
            image,
            (detect_width, detect_height),
            interpolation=cv2.INTER_AREA,
        )

        detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (detect_width, detect_height),
            0.90,
            0.30,
            100,
        )

        _, detections = detector.detect(
            small
        )

        if detections is None:
            return 0

        session = _session(
            FACE_MODEL_PATH
        )

        if len(session.get_inputs()) != 1:
            log.warning(
                "FACE_RESTORE_SKIPPED "
                "reason=incompatible_model_inputs"
            )

            return 0

        input_name = session.get_inputs()[0].name

        template = np.array(
            [
                [192.98138, 239.94708],
                [318.90277, 240.19360],
                [256.63416, 314.01935],
                [201.26117, 371.41043],
                [313.08905, 371.15118],
            ],
            dtype=np.float32,
        )

        face_mask = np.zeros(
            (512, 512),
            dtype=np.float32,
        )

        cv2.ellipse(
            face_mask,
            (256, 275),
            (150, 180),
            0,
            0,
            360,
            1.0,
            -1,
        )

        face_mask = _blur(
            face_mask,
            19.0,
        )

        for detection in detections[:4]:
            x, y, fw, fh = (
                detection[:4] / scale
            )

            if min(fw, fh) < 64:
                continue

            landmarks = (
                detection[4:14]
                .reshape(5, 2)
                .astype(np.float32)
                / scale
            )

            # Sort eyes and mouth corners by image position.
            landmarks[:2] = landmarks[:2][
                np.argsort(
                    landmarks[:2, 0]
                )
            ]

            landmarks[3:5] = landmarks[3:5][
                np.argsort(
                    landmarks[3:5, 0]
                )
            ]

            transform, _ = cv2.estimateAffinePartial2D(
                landmarks,
                template,
                method=cv2.LMEDS,
            )

            if transform is None:
                continue

            if not np.isfinite(transform).all():
                continue

            aligned = cv2.warpAffine(
                image,
                transform,
                (512, 512),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

            rgb = cv2.cvtColor(
                aligned,
                cv2.COLOR_BGR2RGB,
            )

            tensor = np.ascontiguousarray(
                rgb.transpose(2, 0, 1)[None],
                dtype=np.float32,
            )

            tensor = tensor / 127.5 - 1.0

            result = session.run(
                None,
                {input_name: tensor},
            )[0]

            if result.shape != (1, 3, 512, 512):
                continue

            if not np.isfinite(result).all():
                continue

            restored_rgb = _u8(
                (
                    result[0].transpose(1, 2, 0)
                    + 1.0
                ) * 127.5
            )

            restored = cv2.cvtColor(
                restored_rgb,
                cv2.COLOR_RGB2BGR,
            )

            original_y = _gray(
                aligned
            ).astype(np.float32)

            restored_y = _gray(
                restored
            ).astype(np.float32)

            # Only retain bounded high-frequency differences.
            difference = (
                restored_y
                - _blur(restored_y, 1.5)
                - original_y
                + _blur(original_y, 1.5)
            )

            difference = np.clip(
                difference,
                -12.0,
                12.0,
            )

            difference *= (
                face_mask * 0.16
            )

            left = max(
                0,
                int(x - fw * 0.30),
            )

            top = max(
                0,
                int(y - fh * 0.30),
            )

            right = min(
                width,
                int(x + fw * 1.30),
            )

            bottom = min(
                height,
                int(y + fh * 1.30),
            )

            if right <= left or bottom <= top:
                continue

            inverse = cv2.invertAffineTransform(
                transform
            )

            inverse[0, 2] -= left
            inverse[1, 2] -= top

            delta = cv2.warpAffine(
                difference,
                inverse,
                (right - left, bottom - top),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            region = image[
                top:bottom,
                left:right,
            ]

            # Keep RGB channels inside their original headroom.
            upper = (
                255.0
                - region.max(axis=2).astype(
                    np.float32
                )
            )

            lower = region.min(
                axis=2
            ).astype(np.float32)

            delta = np.clip(
                delta,
                -lower,
                upper,
            )

            region[:] = _u8(
                region.astype(np.float32)
                + delta[..., None]
            )

            restored_count += 1

        return restored_count

    except Exception:
        log.exception(
            "FACE_RESTORE_FAILED "
            "keeping_original_face_detail=true"
        )

        return restored_count

    finally:
        session = None
        detector = None

        gc.collect()


def _lap_variance(gray):
    if gray.size == 0:
        return 0.0

    if min(gray.shape[:2]) < 3:
        return 0.0

    # Calculate in strips to avoid a full-resolution
    # floating-point Laplacian buffer.
    height = gray.shape[0]

    count = 0
    total = 0.0
    squared = 0.0

    for y in range(0, height, 128):
        end = min(
            height,
            y + 128,
        )

        top = max(
            0,
            y - 1,
        )

        bottom = min(
            height,
            end + 1,
        )

        lap = cv2.Laplacian(
            gray[top:bottom],
            cv2.CV_32F,
        )

        core = lap[
            y - top:end - top
        ]

        count += core.size

        total += float(
            core.sum(dtype=np.float64)
        )

        squared += float(
            np.square(core).sum(
                dtype=np.float64
            )
        )

    if count == 0:
        return 0.0

    return max(
        0.0,
        squared / count
        - (total / count) ** 2,
    )


def colour_metrics(image):
    """
    Full-image saturation mean and luminance contrast.

    Evaluated strip-by-strip for bounded temporary memory.
    """

    count = 0
    sat_total = 0.0
    gray_total = 0.0
    gray_squared = 0.0

    for y in range(
        0,
        image.shape[0],
        128,
    ):
        strip = image[
            y:y + 128
        ]

        hsv = cv2.cvtColor(
            strip,
            cv2.COLOR_BGR2HSV,
        )

        gray = _gray(
            strip
        ).astype(np.float32)

        count += gray.size

        sat_total += float(
            hsv[..., 1].sum(
                dtype=np.float64
            )
        )

        gray_total += float(
            gray.sum(
                dtype=np.float64
            )
        )

        gray_squared += float(
            np.square(gray).sum(
                dtype=np.float64
            )
        )

    mean = gray_total / count

    contrast = math.sqrt(
        max(
            0.0,
            gray_squared / count
            - mean * mean,
        )
    )

    return {
        "saturation": sat_total / count,
        "contrast": contrast,
    }


def texture_regions(
    gray: np.ndarray,
    faces: list,
) -> list:
    height, width = gray.shape

    block = max(
        24,
        min(
            128,
            min(height, width) // 7,
        ),
    )

    candidates = []

    for y in range(
        0,
        height - block + 1,
        block,
    ):
        for x in range(
            0,
            width - block + 1,
            block,
        ):
            cx = x + block / 2
            cy = y + block / 2

            if any(
                fx <= cx <= fx + fw
                and fy <= cy <= fy + fh
                for fx, fy, fw, fh in faces
            ):
                continue

            patch = gray[
                y:y + block,
                x:x + block,
            ]

            brightness = float(
                patch.mean()
            )

            if (
                brightness < 20
                or brightness > 235
            ):
                continue

            variance = _lap_variance(
                patch
            )

            if variance > 10:
                candidates.append(
                    (
                        variance,
                        (x, y, block, block),
                    )
                )

    candidates.sort(
        key=lambda value: value[0],
        reverse=True,
    )

    return [
        region
        for _, region in candidates[
            :QUALITY_REGIONS
        ]
    ]


def _region_scores(
    gray,
    regions,
):
    scores = []

    height, width = gray.shape

    for x, y, rw, rh in regions:
        x0 = max(0, int(x))
        y0 = max(0, int(y))

        x1 = min(
            width,
            int(x + rw),
        )

        y1 = min(
            height,
            int(y + rh),
        )

        if x1 - x0 < 8 or y1 - y0 < 8:
            continue

        patch = gray[
            y0:y1,
            x0:x1,
        ]

        scores.append(
            _lap_variance(patch)
        )

    return scores


def _mean(values):
    return (
        float(np.mean(values))
        if values
        else None
    )


def quality_metrics(
    image,
    original_shape,
    faces,
    textures,
):
    original_height, original_width = (
        original_shape[:2]
    )

    gray = _gray(
        image
    )

    native_sharpness = _lap_variance(
        gray
    )

    height, width = gray.shape

    sx = width / original_width
    sy = height / original_height

    def project(regions):
        return [
            (
                round(x * sx),
                round(y * sy),
                max(1, round(rw * sx)),
                max(1, round(rh * sy)),
            )
            for x, y, rw, rh in regions
        ]

    native_faces = _region_scores(
        gray,
        project(faces),
    )

    native_textures = _region_scores(
        gray,
        project(textures),
    )

    if gray.shape == (
        original_height,
        original_width,
    ):
        back = gray

    else:
        back = cv2.resize(
            gray,
            (
                original_width,
                original_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

    face_scores = _region_scores(
        back,
        faces,
    )

    texture_scores = _region_scores(
        back,
        textures,
    )

    result = {
        "native": native_sharpness,
        "native_face": _mean(native_faces),
        "native_texture": _mean(native_textures),
        "back": _lap_variance(back),
        "face": _mean(face_scores),
        "texture": _mean(texture_scores),
        "face_regions": face_scores,
        "texture_regions": texture_scores,
    }

    result.update(
        colour_metrics(image)
    )

    return result


def _relative_difference(
    value,
    reference,
):
    if abs(reference) < 1e-6:
        return (
            0.0
            if abs(value) < 1e-6
            else float("inf")
        )

    return abs(
        value - reference
    ) / abs(reference)


def colour_ok(
    metrics,
    original,
):
    for name in (
        "saturation",
        "contrast",
    ):
        reference = original[name]
        measured = metrics[name]

        if reference < 1.0:
            if abs(measured - reference) > 0.30:
                return False

        elif _relative_difference(
            measured,
            reference,
        ) > 0.03:
            return False

    return True


def sharpness_ok(
    metrics,
    baseline,
):
    for name in (
        "native",
        "back",
        "native_face",
        "native_texture",
        "face",
        "texture",
    ):
        reference = baseline.get(
            name
        )

        value = metrics.get(
            name
        )

        if (
            reference is None
            or value is None
            or reference < 1.0
        ):
            continue

        if value < reference:
            return False

    # No detected texture or face region may regress
    # materially while another region compensates for it.
    for name in (
        "face_regions",
        "texture_regions",
    ):
        for value, reference in zip(
            metrics.get(name, []),
            baseline.get(name, []),
        ):
            if (
                reference >= 1.0
                and value < reference * 0.97
            ):
                return False

    return True


def log_metrics(
    label,
    metrics,
):
    def rounded(value):
        if value is None:
            return "n/a"

        return f"{value:.2f}"

    log.info(
        "QUALITY_METRICS stage=%s "
        "native=%s native_face=%s "
        "native_texture=%s back=%s "
        "face=%s texture=%s "
        "saturation=%s contrast=%s "
        "face_regions=%s texture_regions=%s",
        label,
        rounded(metrics["native"]),
        rounded(metrics["native_face"]),
        rounded(metrics["native_texture"]),
        rounded(metrics["back"]),
        rounded(metrics["face"]),
        rounded(metrics["texture"]),
        rounded(metrics["saturation"]),
        rounded(metrics["contrast"]),
        [
            round(v, 2)
            for v in metrics["face_regions"]
        ],
        [
            round(v, 2)
            for v in metrics["texture_regions"]
        ],
    )


def add_fine_grain(
    image: np.ndarray,
) -> None:
    """
    Extremely restrained monochromatic grain.

    Applied only after sharpness evaluation so grain cannot
    be used to pass the detail quality gate.
    """

    if GRAIN <= 0:
        return

    rng = np.random.default_rng(
        3719
    )

    for y in range(
        0,
        image.shape[0],
        128,
    ):
        strip = image[
            y:y + 128
        ]

        gray = _gray(strip).astype(
            np.float32
        )

        noise = rng.standard_normal(
            gray.shape,
            dtype=np.float32,
        )

        weight = (
            _smooth(25, 75, gray)
            * (
                1.0
                - _smooth(195, 235, gray)
            )
        )

        delta = np.clip(
            noise * GRAIN * weight,
            -1.0,
            1.0,
        )

        delta = np.rint(delta).astype(
            np.int16
        )

        changed = (
            strip.astype(np.int16)
            + delta[..., None]
        )

        strip[:] = np.clip(
            changed,
            0,
            255,
        ).astype(np.uint8)


def save_jpeg(
    image: np.ndarray,
    output_path: str,
) -> tuple[int, int]:
    """
    Encode a fresh JPEG directly from the uncompressed result.
    No iterative compression from a previous JPEG.
    """

    if Path(output_path).suffix.lower() not in (
        ".jpg",
        ".jpeg",
    ):
        raise EnhanceError(
            "High-resolution output requires a JPEG filename."
        )

    temporary = output_path + ".part"

    try:
        flags = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            JPEG_QUALITY,
            int(cv2.IMWRITE_JPEG_OPTIMIZE),
            1,
            int(cv2.IMWRITE_JPEG_PROGRESSIVE),
            0,
        ]

        supports_sampling = (
            hasattr(
                cv2,
                "IMWRITE_JPEG_SAMPLING_FACTOR",
            )
            and hasattr(
                cv2,
                "IMWRITE_JPEG_SAMPLING_FACTOR_444",
            )
        )

        if supports_sampling:
            flags.extend(
                [
                    int(
                        cv2.IMWRITE_JPEG_SAMPLING_FACTOR
                    ),
                    int(
                        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
                    ),
                ]
            )

            ok, encoded = cv2.imencode(
                ".jpg",
                image,
                flags,
            )

            if not ok:
                raise EnhanceError(
                    "JPEG encoding failed."
                )

            encoded.tofile(
                temporary
            )

            del encoded

        else:
            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

            with Image.fromarray(rgb) as photo:
                photo.save(
                    temporary,
                    format="JPEG",
                    quality=JPEG_QUALITY,
                    subsampling=0,
                    optimize=True,
                    progressive=False,
                )

            del rgb

        with Image.open(temporary) as check:
            if check.format != "JPEG":
                raise EnhanceError(
                    "Invalid output JPEG."
                )

            if check.size != (
                image.shape[1],
                image.shape[0],
            ):
                raise EnhanceError(
                    "JPEG dimensions changed during encoding."
                )

            if JpegImagePlugin.get_sampling(check) != 0:
                raise EnhanceError(
                    "JPEG chroma subsampling was not disabled."
                )

            check.verify()

        os.replace(
            temporary,
            output_path,
        )

        size = os.path.getsize(
            output_path
        )

        log.info(
            "JPEG_SAVED quality=%d sampling=4:4:4 "
            "bytes=%d dimensions=%dx%d",
            JPEG_QUALITY,
            size,
            image.shape[1],
            image.shape[0],
        )

        return JPEG_QUALITY, size

    finally:
        if os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass


def enhance_super_resolution(
    image: np.ndarray,
    target_width: int,
    target_height: int,
):
    height, width = image.shape[:2]

    check_budget(
        width,
        height,
        target_width,
        target_height,
    )

    noise = estimate_noise(
        image
    )

    faces = detect_faces(
        image
    )

    source_gray = _gray(
        image
    )

    textures = texture_regions(
        source_gray,
        faces,
    )

    del source_gray

    original_metrics = quality_metrics(
        image,
        image.shape,
        faces,
        textures,
    )

    log_metrics(
        "original",
        original_metrics,
    )

    prediction, selected_engine = reconstruct(
        image=image,
        target_width=target_width,
        target_height=target_height,
        denoise_strength=noise,
    )

    gc.collect()

    reference = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_LANCZOS4,
    )

    baseline_metrics = quality_metrics(
        reference,
        image.shape,
        faces,
        textures,
    )

    log_metrics(
        "plain_lanczos",
        baseline_metrics,
    )

    sx = target_width / width
    sy = target_height / height

    projected_faces = [
        (
            round(x * sx),
            round(y * sy),
            max(1, round(fw * sx)),
            max(1, round(fh * sy)),
        )
        for x, y, fw, fh in faces
    ]

    strengths = [
        DETAIL_STRENGTH,
        min(
            1.15,
            DETAIL_STRENGTH * 1.30,
        ),
        min(
            1.30,
            DETAIL_STRENGTH * 1.55,
        ),
    ]

    selected = None
    selected_metrics = None
    selected_strength = None
    attempt_used = 0
    restored_faces = 0

    for attempt, strength in enumerate(
        strengths,
        start=1,
    ):
        log.info(
            "QUALITY_ATTEMPT attempt=%d "
            "engine=%s strength=%.3f",
            attempt,
            selected_engine,
            strength,
        )

        candidate = fuse_details(
            image=image,
            predicted_y=prediction,
            target_width=target_width,
            target_height=target_height,
            noise=noise,
            engine=selected_engine,
            strength=strength,
            faces=projected_faces,
            reference=reference,
        )

        restored = 0

        if faces:
            restored = restore_faces(
                candidate
            )

        metrics = quality_metrics(
            candidate,
            image.shape,
            faces,
            textures,
        )

        log_metrics(
            f"attempt_{attempt}",
            metrics,
        )

        passed_detail = sharpness_ok(
            metrics,
            baseline_metrics,
        )

        passed_colour = colour_ok(
            metrics,
            original_metrics,
        )

        log.info(
            "QUALITY_GATE attempt=%d "
            "detail=%s colour=%s",
            attempt,
            passed_detail,
            passed_colour,
        )

        if passed_detail and passed_colour:
            selected = candidate
            selected_metrics = metrics
            selected_strength = strength
            attempt_used = attempt
            restored_faces = restored

            break

        del candidate

        gc.collect()

    del prediction
    del reference

    gc.collect()

    if selected is None:
        raise EnhanceError(
            "The enhancement did not meet the minimum "
            "detail and color-preservation quality checks. "
            "A softer or incorrectly colored image was not sent."
        )

    add_fine_grain(
        selected
    )

    metadata = {
        "engine": selected_engine,
        "neural": selected_engine == "onnx",
        "faces": len(faces),
        "restored_faces": restored_faces,
        "noise": round(noise, 2),
        "strength": selected_strength,
        "attempt": attempt_used,
        "native_input": True,
        "original_metrics": original_metrics,
        "baseline_metrics": baseline_metrics,
        "output_metrics": selected_metrics,
        "face_regions": faces,
        "texture_regions": textures,
        "original_shape": image.shape,
    }

    return selected, metadata
