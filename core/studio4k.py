"""
Studio 4K photographic reconstruction.

Stages:
    1. Colour-managed decoding.
    2. Native JPEG artifact suppression.
    3. Face and eye analysis.
    4. Isolated x4plus neural reconstruction.
    5. Frequency-separated detail recovery.
    6. Skin-aware multiscale sharpening.
    7. Independent clean-image verification.
    8. Restrained grain.
    9. JPEG Q98 4:4:4 sRGB encoding.
   10. Decoded-output verification.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

from pathlib import Path

import cv2
import numpy as np
import psutil

from PIL import (
    Image,
    ImageCms,
    JpegImagePlugin,
)

from core.base import EnhanceError, EnhanceResult
from core.info import settings
from core import studio_quality as quality


log = logging.getLogger(__name__)


def integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def floating(name: str, default: float) -> float:
    try:
        value = float(
            os.getenv(name, str(default))
        )

        return value if math.isfinite(value) else default

    except (TypeError, ValueError):
        return default


MODEL_PATH = Path(
    os.getenv(
        "STUDIO_MODEL_PATH",
        "/app/sr_weights/RealESRGAN_x4plus.pth",
    )
)

MEMORY_MB = max(
    256,
    integer(
        "STUDIO_MEMORY_MB",
        integer("SR_MEMORY_LIMIT_MB", 512),
    ),
)

MODEL_MIN_MB = max(
    256,
    integer("STUDIO_MODEL_MIN_MB", 850),
)

MODEL_TIMEOUT = max(
    30,
    integer("STUDIO_MODEL_TIMEOUT", 1500),
)

MAX_SOURCE_PIXELS = max(
    1_000_000,
    integer(
        "STUDIO_MAX_SOURCE_PIXELS",
        8_000_000,
    ),
)

STRIP = max(
    24,
    min(
        128,
        integer("STUDIO_STRIP_HEIGHT", 48),
    ),
)

PADDING = 24

GRAIN = float(
    np.clip(
        floating("STUDIO_GRAIN", 0.42),
        0.0,
        0.85,
    )
)

BASE_STRENGTH = float(
    np.clip(
        floating("STUDIO_DETAIL", 1.0),
        0.55,
        1.45,
    )
)

JPEG_QUALITY = 98

_PROGRESS = None


def set_progress_callback(callback) -> None:
    global _PROGRESS
    _PROGRESS = callback


def progress(event: str, **fields) -> None:
    if _PROGRESS is None:
        return

    try:
        _PROGRESS(event, **fields)

    except Exception:
        log.exception(
            "STUDIO_PROGRESS_CALLBACK_FAILED"
        )


def stage(name: str) -> None:
    log.info(
        "STUDIO_STAGE %s",
        name,
    )

    progress(
        "stage",
        stage=name,
    )


def available_memory_mb() -> float:
    process = psutil.Process()

    rss = (
        process.memory_info().rss
        / 1048576
    )

    available = min(
        psutil.virtual_memory().available
        / 1048576,
        max(0.0, MEMORY_MB - rss),
    )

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

    for limit_path, usage_path in locations:
        try:
            limit = Path(
                limit_path
            ).read_text().strip()

            if limit == "max":
                continue

            limit = int(limit)

            usage = int(
                Path(usage_path).read_text().strip()
            )

            if 0 < limit < (1 << 60):
                available = min(
                    available,
                    max(
                        0.0,
                        (limit - usage) / 1048576,
                    ),
                )

        except (OSError, ValueError):
            continue

    return available


def dimensions(
    width: int,
    height: int,
) -> tuple[int, int]:
    if min(width, height) < 1:
        raise EnhanceError(
            "Invalid source dimensions."
        )

    if width >= height:
        return (
            3840,
            max(1, round(height * 3840 / width)),
        )

    return (
        max(1, round(width * 3840 / height)),
        3840,
    )


def clip01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(low: float, high: float, x):
    y = clip01(
        (x - low)
        / max(high - low, 1e-6)
    )

    return y * y * (3.0 - 2.0 * y)


def blur(
    image: np.ndarray,
    sigma: float,
) -> np.ndarray:
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101,
    )


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def u8(image: np.ndarray) -> np.ndarray:
    return np.clip(
        np.rint(image),
        0,
        255,
    ).astype(np.uint8)


def gradient(image: np.ndarray):
    gx = cv2.Sobel(
        image,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
        scale=0.125,
    )

    gy = cv2.Sobel(
        image,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
        scale=0.125,
    )

    return gx, gy


def apply_delta(
    image: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    """
    Apply equal changes to all colour channels.

    Restrict changes to available RGB headroom so
    individual channels do not clip independently.
    """

    minimum = np.min(
        image,
        axis=2,
    ).astype(np.float32)

    maximum = np.max(
        image,
        axis=2,
    ).astype(np.float32)

    delta = np.maximum(
        delta,
        -minimum,
    )

    delta = np.minimum(
        delta,
        255.0 - maximum,
    )

    change = np.rint(
        delta
    ).astype(np.int16)

    result = (
        image.astype(np.int16)
        + change[:, :, None]
    )

    return result.astype(np.uint8)


def orient(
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


def read_source(path: str):
    file = Path(path)

    if not file.is_file():
        raise EnhanceError(
            "The input photograph does not exist."
        )

    if file.stat().st_size > settings.MAX_IMAGE_BYTES:
        raise EnhanceError(
            "The uploaded photograph exceeds the file limit."
        )

    stage("Decoding and checking colour profile")

    try:
        with Image.open(file) as photo:
            width, height = photo.size

            if min(width, height) < 32:
                raise EnhanceError(
                    "The image is too small for reliable enhancement."
                )

            if width * height > min(
                settings.MAX_IMAGE_PIXELS,
                MAX_SOURCE_PIXELS,
            ):
                raise EnhanceError(
                    "The original exceeds the configured "
                    "native-resolution processing limit."
                )

            target_width, target_height = (
                dimensions(width, height)
            )

            estimated_mb = (
                width * height * 15
                + target_width * target_height * 12
                + max(target_width, target_height)
                * (STRIP + PADDING * 2)
                * 145
            ) / 1048576 + 32

            if available_memory_mb() < estimated_mb:
                raise EnhanceError(
                    "Insufficient memory for a verified "
                    "full-resolution 4K export."
                )

            is_jpeg = photo.format in (
                "JPEG",
                "MPO",
            )

            exif = photo.getexif()

            orientation = int(
                exif.get(274, 1)
            )

            if orientation not in range(1, 9):
                orientation = 1

            profile = photo.info.get(
                "icc_profile"
            )

            dpi = photo.info.get(
                "dpi",
                (72, 72),
            )

            photo.load()

            if (
                photo.mode in ("RGBA", "LA")
                or (
                    photo.mode == "P"
                    and "transparency" in photo.info
                )
            ):
                rgba = photo.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    "white",
                )

                background.alpha_composite(
                    rgba
                )

                working = background.convert(
                    "RGB"
                )

            else:
                working = photo

            if profile:
                try:
                    source_profile = (
                        ImageCms.ImageCmsProfile(
                            io.BytesIO(profile)
                        )
                    )

                    rgb = ImageCms.profileToProfile(
                        working,
                        source_profile,
                        ImageCms.createProfile("sRGB"),
                        outputMode="RGB",
                    )

                except Exception as exc:
                    raise EnhanceError(
                        "The input colour profile could not "
                        "be converted reliably to sRGB."
                    ) from exc

            else:
                rgb = working.convert("RGB")

            image = cv2.cvtColor(
                np.asarray(rgb),
                cv2.COLOR_RGB2BGR,
            )

            # Preserve selected safe metadata.
            # Avoid stale thumbnails, GPS, orientation and
            # maker-note offsets from the original JPEG.
            preserved = Image.Exif()

            for tag in (
                270,
                271,
                272,
                305,
                306,
                315,
                33432,
            ):
                if tag in exif:
                    preserved[tag] = exif[tag]

            if 34665 in exif:
                try:
                    source_ifd = exif.get_ifd(
                        34665
                    )

                    selected_ifd = {
                        key: source_ifd[key]
                        for key in (
                            33434,
                            33437,
                            34855,
                            36867,
                            36868,
                            37386,
                            42036,
                        )
                        if key in source_ifd
                    }

                    if selected_ifd:
                        preserved[34665] = selected_ifd

                except Exception:
                    log.warning(
                        "STUDIO_EXIF_SUBIFD_SKIPPED"
                    )

            return (
                image,
                is_jpeg,
                orientation,
                preserved,
                dpi,
            )

    except EnhanceError:
        raise

    except Exception as exc:
        raise EnhanceError(
            "Unable to decode the original photograph."
        ) from exc


def deblock_axis(
    y: np.ndarray,
    strength: float,
) -> None:
    width = y.shape[1]

    if width < 16:
        return

    for x in range(8, width - 3, 8):
        a = y[:, x - 3].copy()
        b = y[:, x - 2].copy()
        c = y[:, x - 1].copy()
        d = y[:, x].copy()
        e = y[:, x + 1].copy()
        f = y[:, x + 2].copy()

        jump = d - c

        interior = (
            np.abs(c - b)
            + np.abs(b - a)
            + np.abs(e - d)
            + np.abs(f - e)
        ) * 0.25

        excess = np.maximum(
            np.abs(jump)
            - 1.25 * interior,
            0.0,
        )

        boundary = smooth(
            0.6,
            4.5,
            excess,
        )

        texture_protection = (
            1.0
            - smooth(3.0, 12.0, interior)
        )

        edge_protection = (
            1.0
            - smooth(
                10.0,
                26.0,
                np.abs(jump),
            )
        )

        correction = (
            jump
            * 0.38
            * boundary
            * texture_protection
            * edge_protection
            * strength
        )

        correction = np.clip(
            correction,
            -5.0,
            5.0,
        )

        y[:, x - 1] = c + correction
        y[:, x] = d - correction

        y[:, x - 2] = b + correction * 0.24
        y[:, x + 1] = e - correction * 0.24


def remove_artifacts(
    image: np.ndarray,
    is_jpeg: bool,
) -> np.ndarray:
    stage("Removing native JPEG artifacts")

    source_y = gray(image)

    height, width = source_y.shape

    score_before = quality.blockiness(
        source_y,
        width,
        height,
    )

    if not is_jpeg and score_before < 0.22:
        log.info(
            "STUDIO_DEBLOCK skipped score=%.4f",
            score_before,
        )

        return image.copy()

    y = source_y.astype(np.float32)

    strength = float(
        np.clip(
            0.35 + score_before * 1.50,
            0.35,
            1.0,
        )
    )

    deblock_axis(
        y,
        strength,
    )

    deblock_axis(
        y.T,
        strength,
    )

    # Edge-preserving cleanup of low-amplitude
    # mosquito noise and ringing.
    base = blur(y, 0.75)

    gx, gy = gradient(base)

    magnitude = cv2.magnitude(
        gx,
        gy,
    )

    edge = smooth(
        4.0,
        18.0,
        magnitude,
    )

    near_edge = cv2.dilate(
        edge,
        np.ones(
            (7, 7),
            dtype=np.uint8,
        ),
    )

    activity = blur(
        np.abs(
            y - blur(y, 1.25)
        ),
        1.6,
    )

    protect_texture = (
        1.0
        - smooth(1.4, 5.5, activity)
    )

    preserved = cv2.bilateralFilter(
        y,
        d=5,
        sigmaColor=7.0,
        sigmaSpace=1.3,
    )

    residual = y - preserved

    weak_residual = (
        1.0
        - smooth(
            3.0,
            9.0,
            np.abs(residual),
        )
    )

    weight = (
        (0.15 + 0.50 * near_edge)
        * (1.0 - edge)
        * protect_texture
        * weak_residual
    )

    y -= np.clip(
        residual * weight,
        -2.25,
        2.25,
    )

    cleaned = apply_delta(
        image,
        y - source_y,
    )

    score_after = quality.blockiness(
        cleaned,
        width,
        height,
    )

    log.info(
        "STUDIO_DEBLOCK before=%.5f after=%.5f "
        "strength=%.3f",
        score_before,
        score_after,
        strength,
    )

    return cleaned


def detect_regions(
    image: np.ndarray,
    target_width: int,
    target_height: int,
):
    stage("Analyzing face and eye regions")

    height, width = image.shape[:2]

    factor = min(
        1.0,
        1000.0 / max(width, height),
    )

    preview = cv2.resize(
        image,
        (
            max(1, round(width * factor)),
            max(1, round(height * factor)),
        ),
        interpolation=cv2.INTER_AREA,
    )

    y = gray(preview)

    faces = []
    eyes = []

    try:
        root = Path(
            cv2.data.haarcascades
        )

        face_detector = cv2.CascadeClassifier(
            str(
                root
                / "haarcascade_frontalface_default.xml"
            )
        )

        eye_detector = cv2.CascadeClassifier(
            str(
                root
                / "haarcascade_eye_tree_eyeglasses.xml"
            )
        )

        if face_detector.empty():
            return faces, eyes

        found = face_detector.detectMultiScale(
            y,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(36, 36),
        )

        sx = target_width / preview.shape[1]
        sy = target_height / preview.shape[0]

        def project(box):
            x, y0, w, h = box

            return (
                round(x * sx),
                round(y0 * sy),
                max(1, round(w * sx)),
                max(1, round(h * sy)),
            )

        for x, y0, w, h in found:
            faces.append(
                project(
                    (
                        int(x),
                        int(y0),
                        int(w),
                        int(h),
                    )
                )
            )

            if eye_detector.empty():
                continue

            upper = y[
                y0 + int(0.14 * h):
                y0 + int(0.62 * h),
                x:x + w,
            ]

            if upper.size == 0:
                continue

            detected = eye_detector.detectMultiScale(
                upper,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(
                    max(8, int(w * 0.10)),
                    max(8, int(h * 0.07)),
                ),
            )

            sorted_eyes = sorted(
                detected,
                key=lambda box: box[2] * box[3],
                reverse=True,
            )

            selected = []

            for ex, ey, ew, eh in sorted_eyes:
                center = ex + ew / 2

                if any(
                    abs(center - previous)
                    < w * 0.20
                    for previous in selected
                ):
                    continue

                if ew > w * 0.52:
                    continue

                selected.append(center)

                eyes.append(
                    project(
                        (
                            int(x + ex),
                            int(
                                y0
                                + h * 0.14
                                + ey
                            ),
                            int(ew),
                            int(eh),
                        )
                    )
                )

                if len(selected) == 2:
                    break

    except (cv2.error, AttributeError):
        log.exception(
            "STUDIO_REGION_DETECTION_FAILED"
        )

    log.info(
        "STUDIO_REGIONS faces=%d eyes=%d",
        len(faces),
        len(eyes),
    )

    return faces, eyes


def neural_prediction(
    image: np.ndarray,
    target_width: int,
    target_height: int,
):
    stage("Preparing Real-ESRGAN x4plus")

    if os.getenv(
        "STUDIO_NEURAL",
        "1",
    ).lower() in ("0", "false", "no"):
        log.warning(
            "STUDIO_FALLBACK neural_disabled"
        )

        return None

    if not MODEL_PATH.is_file():
        log.warning(
            "STUDIO_FALLBACK model_missing path=%s",
            MODEL_PATH,
        )

        return None

    available = available_memory_mb()

    if available < MODEL_MIN_MB:
        log.warning(
            "STUDIO_FALLBACK insufficient_memory "
            "available=%.1f required=%d",
            available,
            MODEL_MIN_MB,
        )

        return None

    process = None

    timer = None

    try:
        with tempfile.TemporaryDirectory(
            prefix="studio-neural-",
        ) as directory:
            input_file = str(
                Path(directory) / "input.npy"
            )

            output_file = str(
                Path(directory) / "prediction.npy"
            )

            np.save(
                input_file,
                image,
                allow_pickle=False,
            )

            environment = os.environ.copy()

            environment["STUDIO_MODEL_PATH"] = str(
                MODEL_PATH
            )

            configured_limit = integer(
                "STUDIO_MODEL_MEMORY_MB",
                1200,
            )

            environment["STUDIO_MODEL_MEMORY_MB"] = str(
                min(
                    configured_limit,
                    max(256, int(available - 100)),
                )
            )

            stage("Neural super-resolution")

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "core.studio_model",
                    input_file,
                    output_file,
                ],
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                bufsize=1,
                env=environment,
            )

            def terminate():
                if process.poll() is None:
                    log.warning(
                        "STUDIO_MODEL_TIMEOUT"
                    )

                    process.kill()

            timer = threading.Timer(
                MODEL_TIMEOUT,
                terminate,
            )

            timer.daemon = True
            timer.start()

            started = time.monotonic()

            if process.stdout is None:
                raise RuntimeError(
                    "Neural progress pipe unavailable."
                )

            for line in process.stdout:
                try:
                    message = json.loads(line)

                except json.JSONDecodeError:
                    continue

                if message.get("event") == "tiles":
                    progress(
                        "tiles",
                        completed=message["completed"],
                        total=message["total"],
                        elapsed=round(
                            time.monotonic()
                            - started,
                            3,
                        ),
                    )

            status = process.wait()

            timer.cancel()

            if status != 0:
                log.warning(
                    "STUDIO_FALLBACK neural_exit=%d",
                    status,
                )

                return None

            if not Path(output_file).is_file():
                log.warning(
                    "STUDIO_FALLBACK missing_prediction"
                )

                return None

            prediction = np.load(
                output_file,
                mmap_mode="r",
                allow_pickle=False,
            )

            expected = (
                image.shape[0] * 4,
                image.shape[1] * 4,
            )

            if (
                prediction.shape != expected
                or prediction.dtype != np.uint8
            ):
                raise RuntimeError(
                    "Unexpected neural prediction."
                )

            interpolation = (
                cv2.INTER_AREA
                if target_width <= prediction.shape[1]
                and target_height <= prediction.shape[0]
                else cv2.INTER_LANCZOS4
            )

            resized = cv2.resize(
                prediction,
                (target_width, target_height),
                interpolation=interpolation,
            )

            del prediction

            log.info(
                "STUDIO_NEURAL_SUCCESS shape=%s",
                resized.shape,
            )

            return resized

    except Exception:
        log.exception(
            "STUDIO_FALLBACK neural_failure"
        )

        return None

    finally:
        if timer is not None:
            timer.cancel()

        if process is not None:
            if process.poll() is None:
                process.kill()

                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    log.error(
                        "STUDIO_MODEL_TERMINATION_TIMEOUT"
                    )

            if process.stdout is not None:
                process.stdout.close()

        gc.collect()


def facial_masks(
    shape: tuple[int, int],
    offset: int,
    faces: list,
    eyes: list,
):
    height, width = shape

    face_mask = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    features = np.zeros_like(
        face_mask
    )

    def ellipse(
        destination,
        cx,
        cy,
        rx,
        ry,
        value,
    ):
        cv2.ellipse(
            destination,
            (
                int(cx),
                int(cy - offset),
            ),
            (
                max(1, int(rx)),
                max(1, int(ry)),
            ),
            0,
            0,
            360,
            float(value),
            -1,
        )

    for x, y, w, h in faces:
        ellipse(
            face_mask,
            x + 0.5 * w,
            y + 0.51 * h,
            0.51 * w,
            0.58 * h,
            1.0,
        )

        # Approximate mouth region.
        ellipse(
            features,
            x + 0.50 * w,
            y + 0.75 * h,
            0.23 * w,
            0.095 * h,
            0.65,
        )

        # Approximate brow band.
        for center in (0.32, 0.68):
            ellipse(
                features,
                x + center * w,
                y + 0.33 * h,
                0.18 * w,
                0.065 * h,
                0.60,
            )

    for x, y, w, h in eyes:
        ellipse(
            features,
            x + 0.50 * w,
            y + 0.50 * h,
            0.58 * w,
            0.53 * h,
            1.0,
        )

    return (
        blur(face_mask, 3.5),
        blur(features, 2.5),
    )


def skin_likelihood(
    reference: np.ndarray,
    activity: np.ndarray,
    face: np.ndarray,
) -> np.ndarray:
    ycc = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2YCrCb,
    )

    cr = ycc[:, :, 1].astype(
        np.float32
    )

    cb = ycc[:, :, 2].astype(
        np.float32
    )

    likelihood = np.exp(
        -0.5
        * (
            ((cr - 150.0) / 22.0) ** 2
            + ((cb - 111.0) / 23.0) ** 2
        )
    )

    smoothness = (
        1.0
        - smooth(2.0, 8.0, activity)
    )

    return clip01(
        blur(
            likelihood
            * smoothness
            * (0.50 + 0.50 * face),
            1.5,
        )
    )


def detail_strip(
    reference: np.ndarray,
    prediction,
    faces: list,
    eyes: list,
    offset: int,
    strength: float,
    neural_weight: float,
) -> np.ndarray:
    y = gray(reference).astype(
        np.float32
    )

    # Frequency separation.
    b0 = blur(y, 0.70)
    b1 = blur(y, 1.35)
    b2 = blur(y, 2.60)
    b3 = blur(y, 4.50)

    fine = y - b0

    weave = b0 - b1

    pattern = b1 - b2

    structure = b2 - b3

    gx, gy = gradient(
        blur(y, 0.75)
    )

    magnitude = cv2.magnitude(
        gx,
        gy,
    )

    edge = smooth(
        1.4,
        12.0,
        magnitude,
    )

    activity = blur(
        np.abs(weave) * 1.8
        + np.abs(pattern)
        + np.abs(fine) * 1.2,
        1.5,
    )

    texture = smooth(
        0.65,
        4.0,
        activity,
    )

    evidence = np.maximum(
        texture,
        edge,
    )

    face, features = facial_masks(
        y.shape,
        offset,
        faces,
        eyes,
    )

    skin = skin_likelihood(
        reference,
        activity,
        face,
    )

    # Never smooth away the reference skin texture.
    # Reduce only the additional enhancement applied.
    skin_guard = (
        1.0 - 0.80 * skin
    )

    face_guard = (
        1.0 - 0.83 * face
    )

    face_guard = np.maximum(
        face_guard,
        features * 0.38,
    )

    highlight_guard = (
        1.0
        - 0.68 * smooth(
            225.0,
            251.0,
            y,
        )
    )

    shadow_guard = (
        0.60
        + 0.40 * smooth(
            10.0,
            42.0,
            y,
        )
    )

    protection = (
        skin_guard
        * face_guard
        * highlight_guard
        * shadow_guard
    )

    neural_detail = np.zeros_like(y)

    if prediction is not None:
        neural = prediction.astype(
            np.float32
        )

        n0 = blur(neural, 0.70)
        n1 = blur(neural, 1.35)
        n2 = blur(neural, 2.60)

        neural_fine = neural - n0

        neural_weave = n0 - n1

        neural_pattern = n1 - n2

        ngx, ngy = gradient(
            blur(neural, 0.85)
        )

        neural_magnitude = cv2.magnitude(
            ngx,
            ngy,
        )

        agreement = (
            gx * ngx + gy * ngy
        ) / (
            magnitude
            * neural_magnitude
            + 0.35
        )

        agreement = smooth(
            0.05,
            0.85,
            agreement,
        )

        confidence = (
            0.10 + 0.90 * agreement
        )

        limit = (
            0.65
            + 4.5 * texture
            + 5.5 * edge
        )

        residual_fine = np.clip(
            neural_fine - fine,
            -limit,
            limit,
        )

        residual_weave = np.clip(
            neural_weave - weave,
            -limit,
            limit,
        )

        residual_pattern = np.clip(
            neural_pattern - pattern,
            -limit,
            limit,
        )

        # Suppress neural residuals that would erase
        # strong detail already present in the reference.
        residual_fine = np.where(
            np.abs(neural_fine) < np.abs(fine),
            residual_fine * 0.12,
            residual_fine,
        )

        residual_weave = np.where(
            np.abs(neural_weave) < np.abs(weave),
            residual_weave * 0.15,
            residual_weave,
        )

        residual_pattern = np.where(
            np.abs(neural_pattern) < np.abs(pattern),
            residual_pattern * 0.22,
            residual_pattern,
        )

        neural_detail = (
            residual_fine * 0.78
            + residual_weave * 0.83
            + residual_pattern * 0.52
        )

        neural_detail *= (
            confidence
            * neural_weight
            * evidence
            * (1.0 - 0.96 * face)
        )

    # Multiscale photographic sharpening.
    # The original photograph remains the tonal anchor.
    fine_sharpen = (
        fine * 0.52
        + weave * 0.52
    )

    medium_sharpen = (
        pattern * 0.36
        + structure * 0.105
    )

    mask = (
        0.05
        + 0.95 * evidence
    )

    photographic_detail = (
        fine_sharpen * (0.55 + 0.45 * texture)
        + medium_sharpen
    ) * mask

    # Light source-only adjustment to eyes, brows and lips.
    facial_detail = (
        fine * 0.15
        + weave * 0.16
        + pattern * 0.08
    )

    facial_detail *= (
        features
        * face
        * edge
    )

    delta = (
        (
            photographic_detail
            + neural_detail
        )
        * protection
        + facial_detail
    ) * strength

    # Suppress large-scale tonal changes.
    delta -= blur(
        delta,
        4.0,
    ) * 0.75

    kernel = np.ones(
        (5, 5),
        dtype=np.uint8,
    )

    minimum = cv2.erode(
        y,
        kernel,
    )

    maximum = cv2.dilate(
        y,
        kernel,
    )

    local_range = maximum - minimum

    # Limit halo generation around sharp reflective edges.
    allowance = (
        0.30
        + 1.15 * texture
        + 0.25 * edge
    )

    allowance *= (
        1.0
        - 0.82 * smooth(
            50.0,
            145.0,
            local_range,
        )
    )

    maximum_change = np.minimum(
        14.0,
        0.70
        + 0.18 * local_range
        + 2.0 * texture,
    )

    maximum_change *= (
        1.0 - 0.58 * face
    )

    delta = np.clip(
        delta,
        -maximum_change,
        maximum_change,
    )

    reconstructed = np.minimum(
        np.maximum(
            y + delta,
            minimum - allowance,
        ),
        maximum + allowance,
    )

    return apply_delta(
        reference,
        reconstructed - y,
    )


def reconstruct(
    reference: np.ndarray,
    prediction,
    faces: list,
    eyes: list,
    strength: float,
    neural_weight: float,
) -> np.ndarray:
    height = reference.shape[0]

    result = np.empty_like(
        reference
    )

    for y0 in range(0, height, STRIP):
        y1 = min(
            height,
            y0 + STRIP,
        )

        p0 = max(
            0,
            y0 - PADDING,
        )

        p1 = min(
            height,
            y1 + PADDING,
        )

        predicted_strip = (
            None
            if prediction is None
            else prediction[p0:p1]
        )

        strip = detail_strip(
            reference[p0:p1],
            predicted_strip,
            faces,
            eyes,
            p0,
            strength,
            neural_weight,
        )

        result[y0:y1] = strip[
            y0 - p0:y1 - p0
        ]

        del strip

    return result


def add_grain(
    image: np.ndarray,
    amount: float,
) -> None:
    if amount <= 0:
        return

    rng = np.random.default_rng(
        82419
    )

    for y0 in range(
        0,
        image.shape[0],
        64,
    ):
        strip = image[y0:y0 + 64]

        y = gray(strip).astype(
            np.float32
        )

        activity = blur(
            np.abs(
                y - blur(y, 1.5)
            ),
            1.5,
        )

        flat = (
            1.0
            - smooth(0.55, 2.30, activity)
        )

        exposure = (
            smooth(18.0, 65.0, y)
            * (
                1.0
                - smooth(
                    198.0,
                    241.0,
                    y,
                )
            )
        )

        grain = rng.standard_normal(
            y.shape,
            dtype=np.float32,
        )

        delta = np.clip(
            grain
            * amount
            * flat
            * exposure,
            -1.25,
            1.25,
        )

        strip[:] = apply_delta(
            strip,
            delta,
        )


def srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(
        ImageCms.createProfile(
            "sRGB"
        )
    ).tobytes()


def save_candidate(
    image: np.ndarray,
    path: str,
    exif,
    dpi,
    profile: bytes,
) -> None:
    height, width = image.shape[:2]

    exif[274] = 1

    exif[256] = width
    exif[257] = height

    if 34665 in exif:
        subifd = exif.get_ifd(
            34665
        )

        subifd[40961] = 1
        subifd[40962] = width
        subifd[40963] = height

        exif[34665] = subifd

    try:
        metadata = exif.tobytes()

        if len(metadata) > 64000:
            raise ValueError(
                "EXIF exceeds JPEG metadata capacity."
            )

    except Exception:
        log.warning(
            "STUDIO_EXIF_REDUCED"
        )

        fallback = Image.Exif()

        fallback[274] = 1
        fallback[256] = width
        fallback[257] = height

        metadata = fallback.tobytes()

    try:
        safe_dpi = (
            max(1, min(65535, round(dpi[0]))),
            max(1, min(65535, round(dpi[1]))),
        )

    except (TypeError, ValueError, IndexError):
        safe_dpi = (72, 72)

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    with Image.fromarray(rgb) as photo:
        photo.save(
            path,
            format="JPEG",
            quality=JPEG_QUALITY,
            subsampling=0,
            optimize=False,
            progressive=False,
            icc_profile=profile,
            exif=metadata,
            dpi=safe_dpi,
        )

    del rgb


def verify_file(
    path: str,
    width: int,
    height: int,
    expected_profile: bytes,
) -> np.ndarray:
    with io.BytesIO() as buffer:
        with Image.new(
            "RGB",
            (16, 16),
            "gray",
        ) as probe:
            probe.save(
                buffer,
                format="JPEG",
                quality=98,
                subsampling=0,
            )

        buffer.seek(0)

        with Image.open(buffer) as probe:
            tables = probe.quantization

    with Image.open(path) as saved:
        if saved.format != "JPEG":
            raise EnhanceError(
                "The final image is not a JPEG."
            )

        if saved.size != (width, height):
            raise EnhanceError(
                "Final JPEG dimensions are incorrect."
            )

        if max(saved.size) != 3840:
            raise EnhanceError(
                "The saved image is not full 4K resolution."
            )

        if JpegImagePlugin.get_sampling(saved) != 0:
            raise EnhanceError(
                "Final JPEG is not 4:4:4."
            )

        if saved.quantization != tables:
            raise EnhanceError(
                "Final JPEG quality-98 verification failed."
            )

        if saved.info.get(
            "icc_profile"
        ) != expected_profile:
            raise EnhanceError(
                "The final sRGB profile is missing or invalid."
            )

        if saved.getexif().get(274, 1) != 1:
            raise EnhanceError(
                "The final EXIF orientation is incorrect."
            )

        saved.verify()

    decoded = cv2.imread(
        path,
        cv2.IMREAD_COLOR
        | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    if decoded is None:
        raise EnhanceError(
            "The final JPEG could not be decoded."
        )

    if decoded.shape[:2] != (
        height,
        width,
    ):
        raise EnhanceError(
            "Decoded JPEG dimensions are incorrect."
        )

    return decoded


def retry_parameters(
    strength: float,
    neural_weight: float,
    grain: float,
    failures: list,
):
    soft_failures = {
        "overall_soft",
        "insufficient_acutance",
        "fabric_soft",
        "fabric_acutance",
        "eyes_soft",
        "face_soft",
    }

    if any(
        failure not in soft_failures
        for failure in failures
    ):
        return (
            max(0.60, strength * 0.82),
            max(0.0, neural_weight * 0.55),
            grain * 0.50,
        )

    return (
        min(1.75, strength * 1.22),
        max(0.0, neural_weight * 0.88),
        grain * 0.80,
    )


def enhance_4k(
    input_path: str,
    output_path: str,
) -> EnhanceResult:
    started = time.perf_counter()

    destination = Path(
        output_path
    )

    if destination.suffix.lower() not in (
        ".jpg",
        ".jpeg",
    ):
        raise EnhanceError(
            "Studio 4K requires a JPEG output path."
        )

    if (
        Path(input_path).resolve()
        == destination.resolve()
    ):
        raise EnhanceError(
            "Input and output paths must differ."
        )

    temporary = None

    try:
        (
            native,
            is_jpeg,
            orientation,
            exif,
            dpi,
        ) = read_source(
            input_path
        )

        cleaned = remove_artifacts(
            native,
            is_jpeg,
        )

        original = orient(
            native,
            orientation,
        )

        cleaned = orient(
            cleaned,
            orientation,
        )

        del native

        height, width = original.shape[:2]

        target_width, target_height = (
            dimensions(width, height)
        )

        log.info(
            "STUDIO_JOB_START source=%dx%d "
            "target=%dx%d available_memory=%.1fMB",
            width,
            height,
            target_width,
            target_height,
            available_memory_mb(),
        )

        faces, eyes = detect_regions(
            cleaned,
            target_width,
            target_height,
        )

        prediction = neural_prediction(
            cleaned,
            target_width,
            target_height,
        )

        neural_used = prediction is not None

        engine = (
            "Real-ESRGAN x4plus"
            if neural_used
            else "Lanczos + photographic detail"
        )

        stage("Building deblocked photographic reference")

        reference = cv2.resize(
            cleaned,
            (target_width, target_height),
            interpolation=cv2.INTER_LANCZOS4,
        )

        del cleaned

        gc.collect()

        strength = BASE_STRENGTH

        neural_weight = (
            0.72 if neural_used else 0.0
        )

        if not neural_used:
            strength *= 1.12

        grain = GRAIN

        profile = srgb_profile()

        handle, temporary = tempfile.mkstemp(
            prefix=".studio4k-",
            suffix=".jpg",
            dir=str(destination.parent),
        )

        os.close(handle)

        last_failures = []

        for attempt in range(1, 5):
            stage(
                f"Recovering photographic detail "
                f"({attempt}/4)"
            )

            log.info(
                "STUDIO_ATTEMPT attempt=%d "
                "strength=%.4f neural_weight=%.4f "
                "grain=%.4f",
                attempt,
                strength,
                neural_weight,
                grain,
            )

            try:
                candidate = reconstruct(
                    reference,
                    prediction,
                    faces,
                    eyes,
                    strength,
                    neural_weight,
                )

            except MemoryError:
                if prediction is None:
                    raise

                log.warning(
                    "STUDIO_RECONSTRUCTION_MEMORY_FALLBACK"
                )

                prediction = None

                neural_used = False

                neural_weight = 0.0

                engine = (
                    "Lanczos + photographic detail"
                )

                gc.collect()

                candidate = reconstruct(
                    reference,
                    None,
                    faces,
                    eyes,
                    strength,
                    neural_weight,
                )

            stage("Checking clean structural detail")

            clean_report = quality.evaluate(
                candidate,
                reference,
                original,
                faces,
                eyes,
                stage=f"clean_{attempt}",
                orientation=orientation,
            )

            if not clean_report["passed"]:
                last_failures = (
                    clean_report["failures"]
                )

                del candidate

                if (
                    "insufficient_reference_edges"
                    in last_failures
                ):
                    break

                (
                    strength,
                    neural_weight,
                    grain,
                ) = retry_parameters(
                    strength,
                    neural_weight,
                    grain,
                    last_failures,
                )

                gc.collect()

                continue

            stage("Applying restrained finishing grain")

            add_grain(
                candidate,
                grain,
            )

            stage("Encoding JPEG Q98 4:4:4 sRGB")

            save_candidate(
                candidate,
                temporary,
                exif,
                dpi,
                profile,
            )

            del candidate

            gc.collect()

            stage("Verifying saved 4K photograph")

            decoded = verify_file(
                temporary,
                target_width,
                target_height,
                profile,
            )

            final_report = quality.evaluate(
                decoded,
                reference,
                original,
                faces,
                eyes,
                stage=f"decoded_jpeg_{attempt}",
                orientation=orientation,
            )

            del decoded

            if not final_report["passed"]:
                last_failures = (
                    final_report["failures"]
                )

                (
                    strength,
                    neural_weight,
                    grain,
                ) = retry_parameters(
                    strength,
                    neural_weight,
                    grain,
                    last_failures,
                )

                gc.collect()

                continue

            overall = final_report[
                "regions"
            ]["all"]

            gain = (
                overall["edge_ratio"] - 1.0
            ) * 100.0

            elapsed = (
                time.perf_counter() - started
            )

            size = os.path.getsize(
                temporary
            )

            result = EnhanceResult(
                output_path=str(destination),
                mode="4k",
                image_type=(
                    "portrait"
                    if faces
                    else "landscape"
                ),
                width=target_width,
                height=target_height,
                elapsed=elapsed,
                engine=engine,
                note=(
                    f"Verified 4K · JPEG Q98 · "
                    f"4:4:4 · sRGB · "
                    f"Edge response +{gain:.1f}% "
                    f"vs deblocked reference"
                ),
                extras={
                    "quality_verified": True,
                    "neural": neural_used,
                    "jpeg_quality": 98,
                    "chroma": "4:4:4",
                    "colour_space": "sRGB",
                    "original_width": width,
                    "original_height": height,
                    "output_bytes": size,
                    "faces": len(faces),
                    "eyes": len(eyes),
                    "attempt": attempt,
                    "strength": strength,
                    "grain": grain,
                    "clean_report": clean_report,
                    "final_report": final_report,
                },
            )

            # Publish only after every verification passes.
            os.replace(
                temporary,
                destination,
            )

            temporary = None

            log.info(
                "STUDIO_JOB_COMPLETE "
                "engine=%s size=%dx%d "
                "bytes=%d attempts=%d "
                "edge_gain=%.3f%% elapsed=%.2fs",
                engine,
                target_width,
                target_height,
                size,
                attempt,
                gain,
                elapsed,
            )

            return result

        log.warning(
            "STUDIO_QUALITY_REJECTED failures=%s",
            last_failures,
        )

        raise EnhanceError(
            "The photograph could not meet the full-resolution "
            "sharpness, artifact and colour requirements after "
            "automatic retries. No unverified output was returned."
        )

    except EnhanceError:
        raise

    except MemoryError as exc:
        log.exception(
            "STUDIO_MEMORY_EXHAUSTED"
        )

        raise EnhanceError(
            "There is insufficient memory for a verified "
            "3840-pixel photograph. No smaller image was returned."
        ) from exc

    except cv2.error as exc:
        log.exception(
            "STUDIO_OPENCV_ERROR"
        )

        raise EnhanceError(
            "The photographic reconstruction operation failed."
        ) from exc

    except Exception as exc:
        log.exception(
            "STUDIO_JOB_FAILED"
        )

        raise EnhanceError(
            "Studio enhancement failed. "
            "No unverified photograph was returned."
        ) from exc

    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(
                    missing_ok=True
                )

            except OSError:
                log.warning(
                    "STUDIO_TEMP_CLEANUP_FAILED"
                )

        gc.collect()
