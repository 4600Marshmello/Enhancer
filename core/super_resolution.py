"""
Full-resolution photographic super-resolution.

Features:
- Real-ESRGAN General x4v3 architecture
- Adaptive general/weak-denoise weight interpolation
- Original-resolution tiled inference
- No whole-image input downscaling
- Original-color reference
- Luminance-only detail fusion
- Protected skin texture
- Local edge limiting
- Optimized JPEG encoding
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
from PIL import Image

from core.base import EnhanceError
from core.info import settings


log = logging.getLogger(__name__)


MODEL_DIRECTORY = Path(
    os.getenv(
        "SR_MODEL_DIR",
        str(settings.MODELS_DIR),
    )
)

GENERAL_MODEL = "realesr-general-x4v3.pth"
WEAK_MODEL = "realesr-general-wdn-x4v3.pth"

MODEL_BASE_URL = (
    "https://github.com/xinntao/Real-ESRGAN/"
    "releases/download/v0.2.5.0/"
)


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _floating(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


TILE_SIZE = max(
    48,
    min(384, _integer("SR_TILE_SIZE", 160)),
)

TILE_PADDING = max(
    36,
    min(96, _integer("SR_TILE_PADDING", 40)),
)

DETAIL_STRENGTH = float(
    np.clip(
        _floating("SR_DETAIL_STRENGTH", 0.72),
        0.0,
        1.0,
    )
)

JPEG_QUALITY = max(
    80,
    min(98, _integer("SR_JPEG_QUALITY", 93)),
)

JPEG_MIN_QUALITY = max(
    75,
    min(
        JPEG_QUALITY,
        _integer("SR_JPEG_MIN_QUALITY", 88),
    ),
)

TARGET_MB = max(
    0.0,
    _floating("SR_TARGET_MB", 4.0),
)

CPU_THREADS = max(
    1,
    _integer("SR_CPU_THREADS", 2),
)

MAX_NATIVE_PIXELS = max(
    1_000_000,
    _integer("SR_MAX_NATIVE_PIXELS", 8_000_000),
)


_INFERENCE_LOCK = threading.RLock()

_MODEL = None
_MODEL_DEVICE = None
_MODEL_STRENGTH = None


def _clip01(value):
    return np.clip(value, 0.0, 1.0)


def _smoothstep(low, high, value):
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


def _model_path(filename: str) -> Path:
    return MODEL_DIRECTORY / filename


def _validate_weights(path: Path) -> None:
    if not path.is_file():
        raise EnhanceError(
            f"Super-resolution weights are missing: {path.name}. "
            "Rebuild the application with the supplied Dockerfile."
        )

    if path.stat().st_size < 3_000_000:
        raise EnhanceError(
            f"Super-resolution weights are incomplete: {path.name}."
        )


def _load_state(torch, filename: str) -> dict:
    path = _model_path(filename)

    _validate_weights(path)

    checkpoint = torch.load(
        str(path),
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise EnhanceError(
            f"Invalid model checkpoint: {filename}"
        )

    if "params_ema" in checkpoint:
        state = checkpoint["params_ema"]

    elif "params" in checkpoint:
        state = checkpoint["params"]

    else:
        state = checkpoint

    if not isinstance(state, dict) or not state:
        raise EnhanceError(
            f"Empty model weights: {filename}"
        )

    return state


def _build_network(torch):
    nn = torch.nn
    functional = torch.nn.functional

    class CompactSuperResolution(nn.Module):
        """
        Compact 4x SRVGG network compatible with the published
        Real-ESRGAN General x4v3 checkpoints.
        """

        def __init__(self):
            super().__init__()

            layers = [
                nn.Conv2d(
                    3,
                    64,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.PReLU(64),
            ]

            for _ in range(32):
                layers.extend(
                    [
                        nn.Conv2d(
                            64,
                            64,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                        ),
                        nn.PReLU(64),
                    ]
                )

            layers.append(
                nn.Conv2d(
                    64,
                    48,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
            )

            self.body = nn.ModuleList(layers)
            self.upsampler = nn.PixelShuffle(4)

        def forward(self, image):
            features = image

            for layer in self.body:
                features = layer(features)

            residual = self.upsampler(features)

            reference = functional.interpolate(
                image,
                scale_factor=4,
                mode="nearest",
            )

            return residual + reference

    return CompactSuperResolution()


def _load_model(denoise_strength: float):
    global _MODEL
    global _MODEL_DEVICE
    global _MODEL_STRENGTH

    try:
        import torch

    except ImportError as exc:
        raise EnhanceError(
            "The neural super-resolution runtime is not installed. "
            "Deploy using the supplied Dockerfile."
        ) from exc

    strength = round(
        float(np.clip(denoise_strength, 0.0, 1.0)),
        2,
    )

    if (
        _MODEL is not None
        and _MODEL_STRENGTH == strength
    ):
        return torch, _MODEL, _MODEL_DEVICE

    torch.set_num_threads(CPU_THREADS)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    log.info(
        "Loading neural super-resolution: "
        "device=%s denoise=%.2f",
        device,
        strength,
    )

    general = _load_state(torch, GENERAL_MODEL)

    weak = _load_state(torch, WEAK_MODEL)

    if general.keys() != weak.keys():
        raise EnhanceError(
            "The super-resolution checkpoints are incompatible."
        )

    merged = {}

    for key, general_tensor in general.items():
        weak_tensor = weak[key]

        if general_tensor.shape != weak_tensor.shape:
            raise EnhanceError(
                "The super-resolution checkpoint shapes differ."
            )

        if general_tensor.is_floating_point():
            merged[key] = (
                general_tensor.float() * strength
                + weak_tensor.float() * (1.0 - strength)
            )
        else:
            merged[key] = general_tensor

    model = _build_network(torch)

    try:
        model.load_state_dict(
            merged,
            strict=True,
        )

    except RuntimeError as exc:
        raise EnhanceError(
            "The downloaded neural weights do not match "
            "the expected network architecture."
        ) from exc

    del merged
    del general
    del weak

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    model = model.to(device)

    if device.type == "cuda" and settings.HALF_PRECISION:
        model = model.half()

    _MODEL = model
    _MODEL_DEVICE = device
    _MODEL_STRENGTH = strength

    gc.collect()

    return torch, model, device


def unload_model() -> None:
    global _MODEL
    global _MODEL_DEVICE
    global _MODEL_STRENGTH

    with _INFERENCE_LOCK:
        _MODEL = None
        _MODEL_DEVICE = None
        _MODEL_STRENGTH = None

        gc.collect()

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except ImportError:
            pass


def estimate_noise(image: np.ndarray) -> float:
    """
    Estimate noise from relatively flat original-resolution areas.
    """

    height, width = image.shape[:2]

    estimates = []

    for fy in (0.20, 0.50, 0.80):
        for fx in (0.20, 0.50, 0.80):
            x = max(
                0,
                min(
                    width - 192,
                    int(width * fx) - 96,
                ),
            )

            y = max(
                0,
                min(
                    height - 192,
                    int(height * fy) - 96,
                ),
            )

            patch = image[
                y:y + 192,
                x:x + 192,
            ]

            if min(patch.shape[:2]) < 8:
                continue

            gray = cv2.cvtColor(
                patch,
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)

            base = _blur(gray, 1.3)

            gx = cv2.Sobel(
                base,
                cv2.CV_32F,
                1,
                0,
                ksize=3,
            )

            gy = cv2.Sobel(
                base,
                cv2.CV_32F,
                0,
                1,
                ksize=3,
            )

            magnitude = cv2.magnitude(gx, gy)

            threshold = float(
                np.percentile(magnitude, 30)
            )

            flat = magnitude <= max(
                threshold,
                3.0,
            )

            laplacian = cv2.Laplacian(
                gray,
                cv2.CV_32F,
            )

            values = laplacian[flat]

            if values.size < 32:
                continue

            median = np.median(values)

            deviation = np.median(
                np.abs(values - median)
            )

            sigma = float(
                deviation / (0.67448975 * np.sqrt(20.0))
            )

            estimates.append(sigma)

    if not estimates:
        return 2.0

    return float(
        np.clip(
            np.percentile(estimates, 40),
            0.0,
            30.0,
        )
    )


def choose_denoise(noise: float) -> float:
    """
    Lower denoising for clean images preserves original texture.

    Quantized strengths avoid unnecessary model reloads.
    """

    override = os.getenv(
        "SR_DENOISE_STRENGTH",
        "",
    ).strip()

    if override:
        try:
            return float(
                np.clip(float(override), 0.0, 1.0)
            )
        except ValueError:
            log.warning(
                "Invalid SR_DENOISE_STRENGTH; using automatic mode"
            )

    if noise < 1.5:
        return 0.20

    if noise < 3.5:
        return 0.30

    if noise < 6.0:
        return 0.45

    if noise < 10.0:
        return 0.60

    return 0.75


def _infer_tile(
    torch,
    model,
    device,
    tile: np.ndarray,
) -> np.ndarray:
    """
    Input and output use OpenCV BGR ordering.
    The model itself receives RGB in the range [0, 1].
    """

    rgb = cv2.cvtColor(
        tile,
        cv2.COLOR_BGR2RGB,
    )

    tensor = torch.from_numpy(
        np.ascontiguousarray(rgb)
    )

    tensor = (
        tensor.permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device)
    )

    if device.type == "cuda" and settings.HALF_PRECISION:
        tensor = tensor.half()
    else:
        tensor = tensor.float()

    tensor.div_(255.0)

    with torch.inference_mode():
        prediction = model(tensor)

        prediction = (
            prediction.clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(dtype=torch.uint8)
        )

        rgb_output = (
            prediction.squeeze(0)
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )

    output = cv2.cvtColor(
        rgb_output,
        cv2.COLOR_RGB2BGR,
    )

    del tensor
    del prediction

    return output


def reconstruct(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    denoise_strength: float,
) -> np.ndarray:
    """
    Run native 4x inference on overlapping source tiles.

    Only the model's predicted luminance is retained. This reduces
    memory requirements and allows original colors to be preserved.

    No full-image source reduction is performed.
    """

    height, width = image.shape[:2]

    if height * width > MAX_NATIVE_PIXELS:
        raise EnhanceError(
            "This image exceeds the configured native-resolution "
            "neural processing limit. Increase SR_MAX_NATIVE_PIXELS "
            "on a server with additional resources."
        )

    with _INFERENCE_LOCK:
        torch, model, device = _load_model(
            denoise_strength
        )

        scale_x = target_width / width
        scale_y = target_height / height

        predicted_y = np.empty(
            (target_height, target_width),
            dtype=np.uint8,
        )

        tile_count = (
            math.ceil(width / TILE_SIZE)
            * math.ceil(height / TILE_SIZE)
        )

        completed = 0

        log.info(
            "Starting native-resolution neural inference: "
            "%dx%d -> %dx%d tiles=%d tile=%d padding=%d",
            width,
            height,
            target_width,
            target_height,
            tile_count,
            TILE_SIZE,
            TILE_PADDING,
        )

        for y in range(0, height, TILE_SIZE):
            bottom = min(
                y + TILE_SIZE,
                height,
            )

            for x in range(0, width, TILE_SIZE):
                right = min(
                    x + TILE_SIZE,
                    width,
                )

                read_x = max(
                    0,
                    x - TILE_PADDING,
                )

                read_y = max(
                    0,
                    y - TILE_PADDING,
                )

                read_right = min(
                    width,
                    right + TILE_PADDING,
                )

                read_bottom = min(
                    height,
                    bottom + TILE_PADDING,
                )

                tile = np.ascontiguousarray(
                    image[
                        read_y:read_bottom,
                        read_x:read_right,
                    ]
                )

                try:
                    prediction = _infer_tile(
                        torch,
                        model,
                        device,
                        tile,
                    )

                except RuntimeError as exc:
                    log.exception(
                        "Neural inference failed at tile %d",
                        completed + 1,
                    )

                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    raise EnhanceError(
                        "Neural reconstruction failed. "
                        "Reduce SR_TILE_SIZE or allocate more memory. "
                        "No interpolation-only result was produced."
                    ) from exc

                prediction_y = cv2.cvtColor(
                    prediction,
                    cv2.COLOR_BGR2GRAY,
                )

                out_left = int(
                    round(x * scale_x)
                )

                out_top = int(
                    round(y * scale_y)
                )

                out_right = int(
                    round(right * scale_x)
                )

                out_bottom = int(
                    round(bottom * scale_y)
                )

                # Use global coordinates to prevent phase changes
                # between adjacent output tiles.
                map_x = (
                    (
                        np.arange(
                            out_left,
                            out_right,
                            dtype=np.float32,
                        )
                        + 0.5
                    )
                    * (4.0 / scale_x)
                    - 0.5
                    - read_x * 4.0
                )

                map_y = (
                    (
                        np.arange(
                            out_top,
                            out_bottom,
                            dtype=np.float32,
                        )
                        + 0.5
                    )
                    * (4.0 / scale_y)
                    - 0.5
                    - read_y * 4.0
                )

                # Mild anti-aliasing for reduction from the
                # network's native 4x result.
                downscale = min(
                    scale_x,
                    scale_y,
                ) / 4.0

                if downscale < 0.90:
                    sigma = min(
                        2.0,
                        0.42 * math.sqrt(
                            max(
                                0.0,
                                1.0 / (downscale ** 2) - 1.0,
                            )
                        ),
                    )

                    if sigma > 0.12:
                        prediction_y = _blur(
                            prediction_y,
                            sigma,
                        )

                grid_x, grid_y = np.meshgrid(
                    map_x,
                    map_y,
                )

                resized = cv2.remap(
                    prediction_y,
                    grid_x,
                    grid_y,
                    interpolation=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_REFLECT_101,
                )

                predicted_y[
                    out_top:out_bottom,
                    out_left:out_right,
                ] = resized

                completed += 1

                if completed % 10 == 0:
                    log.info(
                        "Neural inference progress: %d/%d",
                        completed,
                        tile_count,
                    )

                del tile
                del prediction
                del prediction_y
                del grid_x
                del grid_y
                del resized

        log.info(
            "Native neural reconstruction complete: %d tiles",
            completed,
        )

        return predicted_y


def _skin_mask(
    bgr: np.ndarray,
) -> np.ndarray:
    """
    Soft chroma-based skin protection.

    Used only to reduce sharpening, never to smooth a face.
    """

    ycrcb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2YCrCb,
    )

    cr = ycrcb[..., 1].astype(np.float32)
    cb = ycrcb[..., 2].astype(np.float32)

    mask = (
        _smoothstep(128.0, 139.0, cr)
        * (
            1.0
            - _smoothstep(172.0, 188.0, cr)
        )
        * _smoothstep(72.0, 88.0, cb)
        * (
            1.0
            - _smoothstep(125.0, 142.0, cb)
        )
    )

    return _clip01(
        _blur(mask, 1.4)
    )


def _fuse_tile(
    reference: np.ndarray,
    prediction_y: np.ndarray,
    noise: float,
) -> np.ndarray:
    """
    Reconstruct high-frequency luminance while preserving
    the source photograph's color relationships.
    """

    original_y = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float32)

    neural_y = prediction_y.astype(np.float32)

    skin = _skin_mask(reference)

    original_low = _blur(
        original_y,
        2.0,
    )

    neural_low = _blur(
        neural_y,
        2.0,
    )

    original_detail = (
        original_y - original_low
    )

    neural_detail = (
        neural_y - neural_low
    )

    gx = cv2.Sobel(
        original_y,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gy = cv2.Sobel(
        original_y,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    gradient = (
        cv2.magnitude(gx, gy) / 8.0
    )

    structure = _smoothstep(
        max(0.7, noise * 0.18),
        max(5.0, noise * 0.85),
        gradient,
    )

    structure = _blur(
        structure,
        0.75,
    )

    flat = 1.0 - structure

    noise_factor = float(
        np.clip(
            noise / 9.0,
            0.0,
            1.0,
        )
    )

    # Average brightness and colors remain anchored to the
    # original image rather than the network's interpretation.
    low_frequency_change = np.clip(
        neural_low - original_low,
        -4.0,
        4.0,
    )

    detail_change = (
        neural_detail - original_detail
    )

    blend = DETAIL_STRENGTH * (
        0.50 + 0.50 * structure
    )

    # Protect natural skin while allowing eye, hair and fabric
    # edges to receive stronger reconstruction.
    blend *= (
        1.0 - 0.35 * skin * flat
    )

    # Permit additional cleanup in genuinely noisy flat regions.
    blend += (
        0.16 * noise_factor * flat
    )

    blend = np.clip(
        blend,
        0.0,
        0.90,
    )

    # Restrict neural reconstruction in extremely bright regions.
    highlight_protection = (
        1.0
        - 0.78 * _smoothstep(
            225.0,
            253.0,
            original_y,
        )
    )

    blend *= highlight_protection

    # Preserve existing texture when the neural result
    # attempts to erase strong source detail.
    texture_loss = (
        np.abs(neural_detail)
        < np.abs(original_detail) * 0.60
    )

    original_texture = _smoothstep(
        1.0,
        5.0,
        np.abs(original_detail),
    )

    preservation = (
        texture_loss.astype(np.float32)
        * original_texture
        * (1.0 - noise_factor * 0.65)
    )

    blend *= (
        1.0 - 0.60 * preservation
    )

    delta_limit = (
        5.0
        + 14.0 * structure
        - 2.0 * skin * flat
    )

    reconstructed = (
        original_y
        + np.clip(
            detail_change,
            -delta_limit,
            delta_limit,
        ) * blend
        + low_frequency_change * 0.18
    )

    # Fine local contrast after reconstruction.
    fine = (
        reconstructed
        - _blur(reconstructed, 0.85)
    )

    medium = (
        reconstructed
        - _blur(reconstructed, 1.90)
    )

    fine_gate = _smoothstep(
        max(0.5, noise * 0.14),
        max(2.2, noise * 0.48),
        np.abs(fine),
    )

    texture_gain = (
        0.24 * fine
        + 0.075 * medium
    )

    texture_gain *= (
        fine_gate
        * (0.30 + 0.70 * structure)
        * (1.0 - 0.53 * skin * flat)
        * highlight_protection
    )

    texture_gain = np.clip(
        texture_gain,
        -3.5,
        3.5,
    )

    # Enhance existing reflective metallic points only.
    bright = _smoothstep(
        155.0,
        225.0,
        original_y,
    )

    headroom = (
        1.0
        - _smoothstep(
            230.0,
            253.0,
            original_y,
        )
    )

    positive_peak = np.maximum(
        reconstructed - _blur(
            reconstructed,
            1.45,
        ),
        0.0,
    )

    sparkle = (
        bright
        * headroom
        * structure
        * _smoothstep(
            3.0,
            15.0,
            positive_peak,
        )
        * (1.0 - 0.45 * skin)
        * 2.4
    )

    candidate = (
        reconstructed
        + texture_gain
        + sparkle
    )

    # Prevent very large edge overshoots.
    kernel = np.ones(
        (5, 5),
        dtype=np.uint8,
    )

    lower = cv2.erode(
        original_y,
        kernel,
    )

    upper = cv2.dilate(
        original_y,
        kernel,
    )

    tolerance = (
        0.35 + 1.5 * structure
    )

    candidate = np.minimum(
        np.maximum(
            candidate,
            lower - tolerance,
        ),
        upper + tolerance,
    )

    difference = (
        candidate - original_y
    )

    result = reference.astype(np.float32)

    # Move all three channels equally to preserve chroma.
    positive_room = (
        255.0 - result.max(axis=2)
    )

    negative_room = result.min(axis=2)

    difference = np.clip(
        difference,
        -negative_room,
        positive_room,
    )

    result += difference[..., None]

    return np.clip(
        np.rint(result),
        0,
        255,
    ).astype(np.uint8)


def fuse_details(
    image: np.ndarray,
    predicted_y: np.ndarray,
    target_width: int,
    target_height: int,
    noise: float,
) -> np.ndarray:
    """
    Create an original-color Lanczos reference and merge
    reconstructed detail using overlapping processing tiles.
    """

    reference = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=cv2.INTER_LANCZOS4,
    )

    result = np.empty_like(reference)

    tile_size = 448
    overlap = 20

    for y in range(
        0,
        target_height,
        tile_size,
    ):
        end_y = min(
            y + tile_size,
            target_height,
        )

        for x in range(
            0,
            target_width,
            tile_size,
        ):
            end_x = min(
                x + tile_size,
                target_width,
            )

            read_x = max(
                0,
                x - overlap,
            )

            read_y = max(
                0,
                y - overlap,
            )

            read_end_x = min(
                target_width,
                end_x + overlap,
            )

            read_end_y = min(
                target_height,
                end_y + overlap,
            )

            color_tile = np.ascontiguousarray(
                reference[
                    read_y:read_end_y,
                    read_x:read_end_x,
                ]
            )

            detail_tile = np.ascontiguousarray(
                predicted_y[
                    read_y:read_end_y,
                    read_x:read_end_x,
                ]
            )

            processed = _fuse_tile(
                color_tile,
                detail_tile,
                noise,
            )

            crop_x = x - read_x
            crop_y = y - read_y

            result[
                y:end_y,
                x:end_x,
            ] = processed[
                crop_y:crop_y + end_y - y,
                crop_x:crop_x + end_x - x,
            ]

            del color_tile
            del detail_tile
            del processed

    del reference

    return result


def save_jpeg(
    image: np.ndarray,
    output_path: str,
) -> tuple[int, int]:
    """
    Save optimized photographic JPEG.

    4:4:4 chroma is retained to protect jewelry edges,
    colored embroidery, and other fine color transitions.

    The file size target is soft: quality is never reduced below
    the configured minimum to satisfy it.
    """

    suffix = Path(output_path).suffix.lower()

    if suffix not in (".jpg", ".jpeg"):
        raise EnhanceError(
            "Super-resolution output must use a JPEG filename."
        )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    target_bytes = int(
        TARGET_MB * 1024 * 1024
    )

    quality = JPEG_QUALITY

    temporary_path = output_path + ".part"

    try:
        with Image.fromarray(rgb) as photo:
            while True:
                photo.save(
                    temporary_path,
                    format="JPEG",
                    quality=quality,
                    subsampling=0,
                    optimize=True,
                    progressive=True,
                )

                size = os.path.getsize(
                    temporary_path
                )

                if (
                    target_bytes <= 0
                    or size <= target_bytes
                    or quality <= JPEG_MIN_QUALITY
                ):
                    break

                quality = max(
                    JPEG_MIN_QUALITY,
                    quality - 2,
                )

        os.replace(
            temporary_path,
            output_path,
        )

        log.info(
            "Optimized output: JPEG quality=%d bytes=%d",
            quality,
            size,
        )

        return quality, size

    except (OSError, ValueError) as exc:
        raise EnhanceError(
            "The enhanced JPEG could not be saved."
        ) from exc

    finally:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass

        del rgb


def enhance_super_resolution(
    image: np.ndarray,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, dict]:
    """
    Public entry point for 4K and 8K photographic enhancement.
    """

    original_height, original_width = image.shape[:2]

    if target_width < original_width:
        raise EnhanceError(
            "Super-resolution cannot reduce the image width."
        )

    if target_height < original_height:
        raise EnhanceError(
            "Super-resolution cannot reduce the image height."
        )

    noise = estimate_noise(image)

    denoise_strength = choose_denoise(
        noise
    )

    log.info(
        "Super-resolution analysis: "
        "original=%dx%d requested=%dx%d "
        "noise=%.2f denoise=%.2f",
        original_width,
        original_height,
        target_width,
        target_height,
        noise,
        denoise_strength,
    )

    predicted_y = reconstruct(
        image=image,
        target_width=target_width,
        target_height=target_height,
        denoise_strength=denoise_strength,
    )

    try:
        result = fuse_details(
            image=image,
            predicted_y=predicted_y,
            target_width=target_width,
            target_height=target_height,
            noise=noise,
        )

    finally:
        del predicted_y

    metadata = {
        "neural": True,
        "model": "realesr-general-x4v3",
        "native_input": True,
        "input_width": original_width,
        "input_height": original_height,
        "noise": round(noise, 2),
        "denoise_strength": denoise_strength,
        "detail_strength": DETAIL_STRENGTH,
        "tile_size": TILE_SIZE,
        "tile_padding": TILE_PADDING,
    }

    return result, metadata
