"""
Texture-first image enhancement.

Features:
- Multi-frequency detail extraction
- Directional structure detection
- Texture-aware noise suppression
- Conservative skin enhancement
- Hair and fabric microcontrast
- Metallic highlight refinement
- Source-anchored neural detail fusion
- Colour-preserving luminance adjustments
- Overlapping tile processing

All input and output images use uint8 BGR format.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from core import natural
from core.info import settings


# ---------------------------------------------------------------------------
# Processing constants
# ---------------------------------------------------------------------------

TILE_SIZE = 384
TILE_OVERLAP = 32

MICRO_SIGMA = 0.65
FINE_SIGMA = 1.25
MEDIUM_SIGMA = 2.40
STRUCTURE_SIGMA = 4.20

MAX_DETAIL_CHANGE = 9.0
MAX_SKIN_CHANGE = 5.0
MAX_NEURAL_CHANGE = 14.0

EPSILON = 1e-6


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _validate(image: np.ndarray) -> None:
    if image is None:
        raise ValueError("Image cannot be None.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Expected a three-channel BGR image."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 image data."
        )

    if image.size == 0:
        raise ValueError("Image is empty.")


def _blur(
    image: np.ndarray,
    sigma: float,
) -> np.ndarray:
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def _smoothstep(
    low: float,
    high: float,
    value: np.ndarray,
) -> np.ndarray:
    scale = max(float(high - low), EPSILON)

    t = np.clip(
        (value - low) / scale,
        0.0,
        1.0,
    )

    return t * t * (3.0 - 2.0 * t)


def _luminance(
    image: np.ndarray,
) -> np.ndarray:
    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float32)


def _apply_luminance_delta(
    image: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    """
    Apply the same integer adjustment to B, G and R.

    The available channel headroom limits the adjustment.
    This preserves channel differences without independent
    channel clipping.
    """

    source = image.astype(np.int16)

    positive_room = 255 - source.max(axis=2)
    negative_room = source.min(axis=2)

    adjustment = np.rint(delta)

    adjustment = np.clip(
        adjustment,
        -negative_room,
        positive_room,
    ).astype(np.int16)

    result = source + adjustment[..., None]

    return result.astype(np.uint8)


def _local_statistics(
    luminance: np.ndarray,
    sigma: float = 1.60,
) -> tuple[np.ndarray, np.ndarray]:
    mean = _blur(luminance, sigma)

    square_mean = _blur(
        luminance * luminance,
        sigma,
    )

    variance = np.maximum(
        square_mean - mean * mean,
        0.0,
    )

    deviation = np.sqrt(variance)

    return mean, deviation


# ---------------------------------------------------------------------------
# Structure analysis
# ---------------------------------------------------------------------------

def _structure_maps(
    luminance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate directional consistency using a structure tensor.

    Hair strands and fabric threads commonly exhibit stronger
    directional consistency than unstructured sensor noise.
    """

    gx = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
        scale=0.125,
    )

    gy = cv2.Sobel(
        luminance,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
        scale=0.125,
    )

    magnitude = cv2.magnitude(gx, gy)

    xx = _blur(gx * gx, 1.35)
    yy = _blur(gy * gy, 1.35)
    xy = _blur(gx * gy, 1.35)

    difference = xx - yy

    numerator = np.sqrt(
        difference * difference
        + 4.0 * xy * xy
    )

    denominator = xx + yy + EPSILON

    coherence = np.clip(
        numerator / denominator,
        0.0,
        1.0,
    )

    return magnitude, coherence


def _texture_confidence(
    luminance: np.ndarray,
    noise: float,
    blockiness: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate whether fine variations are likely to represent
    useful image structure rather than random noise.

    This is a confidence heuristic, not semantic recognition.
    """

    _, deviation = _local_statistics(
        luminance,
        1.60,
    )

    magnitude, coherence = _structure_maps(
        luminance
    )

    noise_floor = float(
        np.clip(noise, 0.35, 12.0)
    )

    structured = _smoothstep(
        0.8 + noise_floor * 0.55,
        4.5 + noise_floor * 1.30,
        deviation,
    )

    directional = _smoothstep(
        0.12,
        0.72,
        coherence,
    )

    gradient_support = _smoothstep(
        0.65 + noise_floor * 0.25,
        3.80 + noise_floor * 0.85,
        magnitude,
    )

    confidence = structured * (
        0.55
        + 0.25 * directional
        + 0.20 * gradient_support
    )

    compression = float(
        np.clip(
            (blockiness - 1.15) / 1.50,
            0.0,
            1.0,
        )
    )

    confidence *= 1.0 - 0.38 * compression

    confidence = _blur(confidence, 0.65)

    return (
        np.clip(confidence, 0.0, 1.0),
        magnitude,
        coherence,
    )


# ---------------------------------------------------------------------------
# Face and skin protection
# ---------------------------------------------------------------------------

def _portrait_masks(
    image: np.ndarray,
    analysis: natural.Analysis,
    offset_x: int,
    offset_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]

    if analysis.image_type in ("text", "anime"):
        return (
            np.zeros((height, width), np.float32),
            np.zeros((height, width), np.float32),
        )

    face_mask = natural._region_mask(
        shape=(height, width),
        regions=analysis.faces,
        analysis=analysis,
        offset_x=offset_x,
        offset_y=offset_y,
        scale_x=0.65,
        scale_y=0.74,
    )

    eye_mask = natural._region_mask(
        shape=(height, width),
        regions=analysis.eyes,
        analysis=analysis,
        offset_x=offset_x,
        offset_y=offset_y,
        scale_x=0.72,
        scale_y=0.68,
    )

    skin = natural._skin_mask(
        image,
        face_mask,
    )

    skin = np.clip(
        skin * (1.0 - eye_mask),
        0.0,
        1.0,
    )

    return skin, eye_mask


# ---------------------------------------------------------------------------
# Adaptive noise suppression
# ---------------------------------------------------------------------------

def _clean_luminance(
    luminance: np.ndarray,
    confidence: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    noise: float,
    blockiness: float,
    image_type: str,
) -> np.ndarray:
    """
    Apply restrained cleanup only where structure is weak.

    The goal is not to make every surface smooth.
    """

    if image_type == "text":
        return luminance

    strength = float(
        np.clip(
            settings.DENOISE_STRENGTH / 6.0,
            0.0,
            1.50,
        )
    )

    compression = float(
        np.clip(
            (blockiness - 1.20) / 1.40,
            0.0,
            1.0,
        )
    )

    amount = float(
        np.clip(
            (noise - 0.80) / 11.0
            + 0.15 * compression,
            0.0,
            0.52,
        )
    )

    amount = min(
        0.58,
        amount * strength,
    )

    if amount < 0.015:
        return luminance

    sigma_color = float(
        np.clip(
            4.0 + noise * 1.40,
            4.0,
            20.0,
        )
    )

    filtered = cv2.bilateralFilter(
        luminance,
        d=5,
        sigmaColor=sigma_color,
        sigmaSpace=1.25,
    )

    blend = (
        amount
        * (1.0 - 0.88 * confidence)
        * (1.0 - 0.55 * skin)
        * (1.0 - 0.85 * eyes)
    )

    return luminance + (
        filtered - luminance
    ) * blend


# ---------------------------------------------------------------------------
# Highlight and metallic detail
# ---------------------------------------------------------------------------

def _metallic_detail(
    luminance: np.ndarray,
    fine: np.ndarray,
    medium: np.ndarray,
    confidence: np.ndarray,
    skin: np.ndarray,
    magnitude: np.ndarray,
    image_type: str,
) -> np.ndarray:
    """
    Refine existing reflective highlights.

    No synthetic sparkles are drawn.
    """

    brightness = _smoothstep(
        145.0,
        225.0,
        luminance,
    )

    highlight_rolloff = (
        1.0
        - _smoothstep(
            235.0,
            254.0,
            luminance,
        )
    )

    local_contrast = _smoothstep(
        1.5,
        12.0,
        np.abs(fine) + np.abs(medium),
    )

    edge_limit = (
        1.0
        - 0.75 * _smoothstep(
            25.0,
            65.0,
            magnitude,
        )
    )

    mask = (
        brightness
        * highlight_rolloff
        * local_contrast
        * confidence
        * edge_limit
        * (1.0 - 0.95 * skin)
    )

    strength = (
        0.42
        if image_type == "jewellery"
        else 0.22
    )

    detail = (
        fine * 0.75
        + medium * 0.25
    )

    return np.clip(
        detail * mask * strength,
        -2.8,
        3.5,
    )


# ---------------------------------------------------------------------------
# Halo prevention
# ---------------------------------------------------------------------------

def _limit_detail(
    luminance: np.ndarray,
    delta: np.ndarray,
    skin: np.ndarray,
    magnitude: np.ndarray,
) -> np.ndarray:
    """
    Limit overshoot around high-contrast boundaries.
    """

    kernel = np.ones(
        (3, 3),
        dtype=np.uint8,
    )

    local_min = cv2.erode(
        luminance,
        kernel,
    )

    local_max = cv2.dilate(
        luminance,
        kernel,
    )

    edge_protection = (
        1.0
        - 0.88 * _smoothstep(
            18.0,
            65.0,
            magnitude,
        )
    )

    delta = delta * edge_protection

    maximum = (
        MAX_DETAIL_CHANGE
        * (1.0 - skin)
        + MAX_SKIN_CHANGE * skin
    )

    delta = np.clip(
        delta,
        -maximum,
        maximum,
    )

    allowance = (
        1.50 - 0.85 * skin
    )

    lower = (
        local_min
        - luminance
        - allowance
    )

    upper = (
        local_max
        - luminance
        + allowance
    )

    return np.clip(
        delta,
        lower,
        upper,
    )


# ---------------------------------------------------------------------------
# Multi-frequency texture enhancement
# ---------------------------------------------------------------------------

def _detail_delta(
    luminance: np.ndarray,
    confidence: np.ndarray,
    magnitude: np.ndarray,
    coherence: np.ndarray,
    skin: np.ndarray,
    eyes: np.ndarray,
    analysis: natural.Analysis,
    mode: str,
) -> np.ndarray:
    """
    Extract independent spatial-frequency bands.

    Micro:
        Fine texture and small surface variations.

    Fine:
        Hair, fabric threads and small engraved details.

    Medium:
        Local material definition.

    Structure:
        Broader local contrast.
    """

    strength = float(
        np.clip(
            settings.SHARPEN_AMOUNT,
            0.0,
            1.25,
        )
    )

    if strength <= 0.0:
        return np.zeros_like(luminance)

    if mode == "enhance":
        strength *= 1.08

    if mode == "face":
        strength *= 0.92

    if analysis.image_type == "compressed":
        strength *= 0.70

    elif analysis.image_type == "lowlight":
        strength *= 0.72

    elif analysis.image_type == "text":
        strength *= 0.55

    elif analysis.image_type == "anime":
        strength *= 0.55

    elif analysis.image_type == "jewellery":
        strength *= 1.10

    if analysis.sharpness > 550.0:
        strength *= 0.78

    radius = float(
        np.clip(
            settings.SHARPEN_RADIUS,
            0.65,
            1.35,
        )
    )

    blur_micro = _blur(
        luminance,
        MICRO_SIGMA * radius,
    )

    blur_fine = _blur(
        luminance,
        FINE_SIGMA * radius,
    )

    blur_medium = _blur(
        luminance,
        MEDIUM_SIGMA * radius,
    )

    blur_structure = _blur(
        luminance,
        STRUCTURE_SIGMA * radius,
    )

    micro = luminance - blur_micro
    fine = blur_micro - blur_fine
    medium = blur_fine - blur_medium
    structure = blur_medium - blur_structure

    # Avoid treating extremely weak random fluctuations as detail.
    noise_floor = float(
        np.clip(
            analysis.noise,
            0.0,
            12.0,
        )
    )

    micro_gate = _smoothstep(
        0.20 + noise_floor * 0.18,
        1.00 + noise_floor * 0.65,
        np.abs(micro),
    )

    fine_gate = _smoothstep(
        0.20 + noise_floor * 0.10,
        1.30 + noise_floor * 0.40,
        np.abs(fine),
    )

    direction = _smoothstep(
        0.20,
        0.80,
        coherence,
    )

    strand_support = (
        direction
        * confidence
        * _smoothstep(
            1.0,
            6.0,
            magnitude,
        )
    )

    # Protect skin while retaining real surface variation.
    micro_weight = (
        0.66
        * (1.0 - 0.44 * skin)
        * micro_gate
    )

    fine_weight = (
        0.54
        * (1.0 - 0.30 * skin)
        * fine_gate
    )

    medium_weight = (
        0.29
        * (1.0 - 0.36 * skin)
    )

    structure_weight = (
        0.11
        * (1.0 - 0.50 * skin)
    )

    # Directional structures receive extra support.
    micro_weight *= (
        1.0 + 0.24 * strand_support
    )

    fine_weight *= (
        1.0 + 0.35 * strand_support
    )

    # Small boost around detected eyes.
    eye_support = (
        1.0 + 0.16 * eyes
    )

    delta = (
        micro * micro_weight
        + fine * fine_weight
        + medium * medium_weight
        + structure * structure_weight
    )

    delta *= confidence
    delta *= eye_support

    metallic = _metallic_detail(
        luminance=luminance,
        fine=fine,
        medium=medium,
        confidence=confidence,
        skin=skin,
        magnitude=magnitude,
        image_type=analysis.image_type,
    )

    delta += metallic

    # Avoid noisy crushed shadows and clipped highlights.
    shadow_protection = _smoothstep(
        3.0,
        25.0,
        luminance,
    )

    highlight_protection = (
        1.0
        - 0.75 * _smoothstep(
            238.0,
            254.0,
            luminance,
        )
    )

    delta *= shadow_protection
    delta *= highlight_protection
    delta *= strength

    return _limit_detail(
        luminance,
        delta,
        skin,
        magnitude,
    )


# ---------------------------------------------------------------------------
# Original-resolution processing
# ---------------------------------------------------------------------------

def _process_tile(
    image: np.ndarray,
    analysis: natural.Analysis,
    mode: str,
    offset_x: int,
    offset_y: int,
) -> np.ndarray:
    luminance = _luminance(image)

    skin, eyes = _portrait_masks(
        image,
        analysis,
        offset_x,
        offset_y,
    )

    confidence, magnitude, coherence = (
        _texture_confidence(
            luminance,
            float(analysis.noise),
            float(analysis.blockiness),
        )
    )

    clean = _clean_luminance(
        luminance=luminance,
        confidence=confidence,
        skin=skin,
        eyes=eyes,
        noise=float(analysis.noise),
        blockiness=float(analysis.blockiness),
        image_type=analysis.image_type,
    )

    detail = _detail_delta(
        luminance=clean,
        confidence=confidence,
        magnitude=magnitude,
        coherence=coherence,
        skin=skin,
        eyes=eyes,
        analysis=analysis,
        mode=mode,
    )

    cleanup_delta = clean - luminance

    total_delta = cleanup_delta + detail

    return _apply_luminance_delta(
        image,
        total_delta,
    )


def enhance(
    image: np.ndarray,
    analysis: natural.Analysis,
    mode: str = "auto",
) -> np.ndarray:
    """
    Enhance the image at its original resolution.
    """

    _validate(image)

    height, width = image.shape[:2]

    if (
        height != analysis.height
        or width != analysis.width
    ):
        raise ValueError(
            "Image dimensions do not match analysis."
        )

    if min(height, width) < 3:
        return image.copy()

    if mode in ("colour", "denoise"):
        return natural.enhance(
            image,
            analysis,
            mode=mode,
        )

    output = np.empty_like(image)

    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            end_x = min(
                x + TILE_SIZE,
                width,
            )

            end_y = min(
                y + TILE_SIZE,
                height,
            )

            left = max(
                0,
                x - TILE_OVERLAP,
            )

            top = max(
                0,
                y - TILE_OVERLAP,
            )

            right = min(
                width,
                end_x + TILE_OVERLAP,
            )

            bottom = min(
                height,
                end_y + TILE_OVERLAP,
            )

            tile = np.ascontiguousarray(
                image[top:bottom, left:right]
            )

            processed = _process_tile(
                image=tile,
                analysis=analysis,
                mode=mode,
                offset_x=left,
                offset_y=top,
            )

            crop_x = x - left
            crop_y = y - top

            output[y:end_y, x:end_x] = processed[
                crop_y:crop_y + end_y - y,
                crop_x:crop_x + end_x - x,
            ]

            del tile
            del processed

    return output


# ---------------------------------------------------------------------------
# Neural fusion and upscale refinement
# ---------------------------------------------------------------------------

def _fusion_tile(
    reference: np.ndarray,
    neural: Optional[np.ndarray],
    image_type: str,
    noise: float,
) -> np.ndarray:
    """
    Preserve reference colour and structure.

    Only selected high-frequency neural information is
    transferred to the reference image.
    """

    source_y = _luminance(reference)

    confidence, magnitude, coherence = (
        _texture_confidence(
            source_y,
            noise * 0.55,
            1.0,
        )
    )

    source_blur = _blur(
        source_y,
        1.35,
    )

    source_fine = source_y - source_blur

    source_medium = (
        source_blur
        - _blur(source_y, 2.80)
    )

    directional = _smoothstep(
        0.18,
        0.78,
        coherence,
    )

    strength = float(
        np.clip(
            settings.SHARPEN_AMOUNT,
            0.0,
            1.25,
        )
    )

    if neural is not None:
        neural_y = _luminance(neural)

        neural_fine = (
            neural_y
            - _blur(neural_y, 1.35)
        )

        # Compare broader structure rather than raw pixels.
        source_structure = _blur(
            source_y,
            2.20,
        )

        neural_structure = _blur(
            neural_y,
            2.20,
        )

        disagreement = np.abs(
            source_structure
            - neural_structure
        )

        agreement = (
            1.0
            - _smoothstep(
                5.0,
                24.0,
                disagreement,
            )
        )

        residual = (
            neural_fine - source_fine
        )

        residual = np.clip(
            residual,
            -MAX_NEURAL_CHANGE,
            MAX_NEURAL_CHANGE,
        )

        neural_strength = 0.64

        if image_type == "portrait":
            neural_strength = 0.50

        elif image_type == "jewellery":
            neural_strength = 0.72

        elif image_type in ("text", "anime"):
            neural_strength = 0.40

        elif image_type in (
            "compressed",
            "lowlight",
        ):
            neural_strength = 0.46

        support = (
            0.12 + 0.88 * confidence
        )

        transferred = (
            residual
            * agreement
            * support
            * neural_strength
        )

        refinement = (
            source_fine * 0.15
            + source_medium * 0.08
        )

        refinement *= confidence
        refinement *= strength

        delta = transferred + refinement

    else:
        # Conservative interpolation refinement.
        # This does not claim to reconstruct missing detail.
        delta = (
            source_fine * 0.32
            + source_medium * 0.16
        )

        delta *= confidence
        delta *= (
            1.0 + 0.15 * directional
        )

        delta *= strength

    edge_protection = (
        1.0
        - 0.78 * _smoothstep(
            20.0,
            65.0,
            magnitude,
        )
    )

    delta *= edge_protection

    delta *= _smoothstep(
        3.0,
        20.0,
        source_y,
    )

    delta *= (
        1.0
        - 0.80 * _smoothstep(
            240.0,
            255.0,
            source_y,
        )
    )

    limit = (
        6.0
        if image_type == "portrait"
        else 9.0
    )

    delta = np.clip(
        delta,
        -limit,
        limit,
    )

    return _apply_luminance_delta(
        reference,
        delta,
    )


def fuse_upscale(
    reference: np.ndarray,
    neural: Optional[np.ndarray] = None,
    image_type: str = "landscape",
    noise: float = 0.0,
) -> np.ndarray:
    """
    Fuse a neural upscale with an independently resized
    source reference.

    If neural is None, apply restrained interpolation
    refinement only.

    Input images are never modified.
    """

    _validate(reference)

    if neural is not None:
        _validate(neural)

        if neural.shape != reference.shape:
            raise ValueError(
                "Neural and reference dimensions must match."
            )

    height, width = reference.shape[:2]

    if min(height, width) < 3:
        return reference.copy()

    output = np.empty_like(reference)

    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            end_x = min(
                x + TILE_SIZE,
                width,
            )

            end_y = min(
                y + TILE_SIZE,
                height,
            )

            left = max(
                0,
                x - TILE_OVERLAP,
            )

            top = max(
                0,
                y - TILE_OVERLAP,
            )

            right = min(
                width,
                end_x + TILE_OVERLAP,
            )

            bottom = min(
                height,
                end_y + TILE_OVERLAP,
            )

            source_tile = np.ascontiguousarray(
                reference[top:bottom, left:right]
            )

            neural_tile = None

            if neural is not None:
                neural_tile = np.ascontiguousarray(
                    neural[top:bottom, left:right]
                )

            result = _fusion_tile(
                reference=source_tile,
                neural=neural_tile,
                image_type=image_type,
                noise=float(noise),
            )

            crop_x = x - left
            crop_y = y - top

            output[y:end_y, x:end_x] = result[
                crop_y:crop_y + end_y - y,
                crop_x:crop_x + end_x - x,
            ]

            del source_tile
            del neural_tile
            del result

    return output
