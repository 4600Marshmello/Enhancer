"""
Quality verification for studio 4K processing.

All sharpness comparisons use a deblocked Lanczos
reference, never the untreated compressed input.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np


log = logging.getLogger(__name__)


def gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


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


def gradients(
    image: np.ndarray,
    sigma: float,
):
    value = blur(
        image.astype(np.float32),
        sigma,
    )

    gx = cv2.Sobel(
        value,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
        scale=0.125,
    )

    gy = cv2.Sobel(
        value,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
        scale=0.125,
    )

    return gx, gy


def blockiness(
    image: np.ndarray,
    native_width: int,
    native_height: int,
) -> float:
    """
    Measure excess discontinuity on the original JPEG grid.

    The image is reduced to the source dimensions before
    measuring the eight-pixel boundary spacing.
    """

    y = gray(image)

    if y.shape != (
        native_height,
        native_width,
    ):
        y = cv2.resize(
            y,
            (native_width, native_height),
            interpolation=cv2.INTER_AREA,
        )

    y = y.astype(np.float32)

    def axis_score(value):
        if value.shape[1] < 24:
            return 0.0

        difference = np.abs(
            np.diff(value, axis=1)
        )

        difference = np.minimum(
            difference,
            20.0,
        )

        locations = np.arange(
            7,
            difference.shape[1] - 2,
            8,
        )

        if locations.size == 0:
            return 0.0

        boundary = difference[:, locations]

        neighbours = (
            difference[:, locations - 2]
            + difference[:, locations - 1]
            + difference[:, locations + 1]
            + difference[:, locations + 2]
        ) * 0.25

        return float(
            np.mean(boundary)
            - np.mean(neighbours)
        )

    return max(
        0.0,
        0.5 * (
            axis_score(y)
            + axis_score(y.T)
        ),
    )


def colour_difference(
    candidate: np.ndarray,
    original: np.ndarray,
) -> dict:
    """
    Compare low-frequency appearance against the original
    colour-managed photograph.
    """

    height, width = original.shape[:2]

    factor = min(
        1.0,
        768.0 / max(height, width),
    )

    size = (
        max(1, round(width * factor)),
        max(1, round(height * factor)),
    )

    original_small = cv2.resize(
        original,
        size,
        interpolation=cv2.INTER_AREA,
    )

    candidate_small = cv2.resize(
        candidate,
        size,
        interpolation=cv2.INTER_AREA,
    )

    original_ycc = cv2.cvtColor(
        original_small,
        cv2.COLOR_BGR2YCrCb,
    ).astype(np.float32)

    candidate_ycc = cv2.cvtColor(
        candidate_small,
        cv2.COLOR_BGR2YCrCb,
    ).astype(np.float32)

    delta = candidate_ycc - original_ycc

    chroma = np.sqrt(
        delta[:, :, 1] ** 2
        + delta[:, :, 2] ** 2
    )

    original_y = original_ycc[:, :, 0]

    candidate_y = candidate_ycc[:, :, 0]

    original_std = float(
        np.std(original_y)
    )

    candidate_std = float(
        np.std(candidate_y)
    )

    channel_shift = np.mean(
        candidate_small.astype(np.float32)
        - original_small.astype(np.float32),
        axis=(0, 1),
    )

    return {
        "mean_chroma": float(
            np.mean(chroma)
        ),
        "p95_chroma": float(
            np.percentile(chroma, 95)
        ),
        "brightness_shift": float(
            np.mean(delta[:, :, 0])
        ),
        "luma_mae": float(
            np.mean(
                np.abs(delta[:, :, 0])
            )
        ),
        "contrast_shift": float(
            abs(candidate_std - original_std)
            / max(original_std, 10.0)
        ),
        "maximum_channel_shift": float(
            np.max(
                np.abs(channel_shift)
            )
        ),
    }


def region_masks(
    reference_strip: np.ndarray,
    faces: list,
    eyes: list,
    y_offset: int,
):
    height, width = reference_strip.shape

    face = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    eye = np.zeros_like(face)

    for x, y, w, h in faces:
        cv2.ellipse(
            face,
            (
                int(x + w * 0.5),
                int(y + h * 0.5 - y_offset),
            ),
            (
                max(1, int(w * 0.49)),
                max(1, int(h * 0.56)),
            ),
            0,
            0,
            360,
            1,
            -1,
        )

    for x, y, w, h in eyes:
        cv2.ellipse(
            eye,
            (
                int(x + w * 0.5),
                int(y + h * 0.5 - y_offset),
            ),
            (
                max(1, int(w * 0.55)),
                max(1, int(h * 0.50)),
            ),
            0,
            0,
            360,
            1,
            -1,
        )

    y = reference_strip.astype(
        np.float32
    )

    activity = blur(
        np.abs(
            y - blur(y, 1.8)
        ),
        2.5,
    )

    face_bool = face.astype(bool)

    eye_bool = eye.astype(bool)

    fabric = (
        (activity >= 1.5)
        & ~face_bool
    )

    background = (
        (activity < 0.45)
        & ~face_bool
    )

    return {
        "all": np.ones_like(
            face,
            dtype=bool,
        ),
        "face": face_bool,
        "eyes": eye_bool,
        "fabric": fabric,
        "background": background,
    }


def structural_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
    faces: list,
    eyes: list,
) -> dict:
    candidate_y = gray(candidate)

    reference_y = gray(reference)

    if candidate_y.shape != reference_y.shape:
        raise ValueError(
            "Reference and candidate dimensions differ."
        )

    height, width = reference_y.shape

    accumulators = {
        name: {
            "pixels": 0,
            "edges": 0,
            "reference_fine": 0.0,
            "candidate_fine": 0.0,
            "reference_medium": 0.0,
            "candidate_medium": 0.0,
            "reference_noise": 0.0,
            "candidate_noise": 0.0,
        }
        for name in (
            "all",
            "face",
            "eyes",
            "fabric",
            "background",
        )
    }

    for y0 in range(0, height, 64):
        y1 = min(height, y0 + 64)

        p0 = max(0, y0 - 16)

        p1 = min(height, y1 + 16)

        crop = slice(
            y0 - p0,
            y1 - p0,
        )

        ref = reference_y[p0:p1]
        test = candidate_y[p0:p1]

        masks = region_masks(
            ref,
            faces,
            eyes,
            p0,
        )

        rfx, rfy = gradients(ref, 0.85)
        cfx, cfy = gradients(test, 0.85)

        rmx, rmy = gradients(ref, 2.15)
        cmx, cmy = gradients(test, 2.15)

        rfx = rfx[crop]
        rfy = rfy[crop]

        cfx = cfx[crop]
        cfy = cfy[crop]

        rmx = rmx[crop]
        rmy = rmy[crop]

        cmx = cmx[crop]
        cmy = cmy[crop]

        fine = cv2.magnitude(
            rfx,
            rfy,
        )

        medium = cv2.magnitude(
            rmx,
            rmy,
        )

        aligned_fine = (
            cfx * rfx
            + cfy * rfy
        ) / np.maximum(fine, 1e-5)

        aligned_medium = (
            cmx * rmx
            + cmy * rmy
        ) / np.maximum(medium, 1e-5)

        aligned_fine = np.clip(
            aligned_fine,
            0.0,
            fine * 1.65,
        )

        aligned_medium = np.clip(
            aligned_medium,
            0.0,
            medium * 1.65,
        )

        valid_edges = (
            (fine > 2.0)
            & (medium > 0.95)
            & (fine < 90.0)
        )

        if width > 16:
            valid_edges[:, :6] = False
            valid_edges[:, -6:] = False

        if y0 == 0:
            valid_edges[:6] = False

        if y1 == height:
            valid_edges[-6:] = False

        ref_float = ref.astype(
            np.float32
        )

        test_float = test.astype(
            np.float32
        )

        ref_noise = np.abs(
            ref_float - blur(ref_float, 0.75)
        )[crop]

        test_noise = np.abs(
            test_float - blur(test_float, 0.75)
        )[crop]

        for name, region in masks.items():
            region = region[crop]

            record = accumulators[name]

            count = int(
                np.count_nonzero(region)
            )

            if count == 0:
                continue

            record["pixels"] += count

            record["reference_noise"] += float(
                np.sum(
                    ref_noise[region],
                    dtype=np.float64,
                )
            )

            record["candidate_noise"] += float(
                np.sum(
                    test_noise[region],
                    dtype=np.float64,
                )
            )

            selected = region & valid_edges

            edge_count = int(
                np.count_nonzero(selected)
            )

            if edge_count == 0:
                continue

            record["edges"] += edge_count

            for key, values in (
                ("reference_fine", fine),
                ("candidate_fine", aligned_fine),
                ("reference_medium", medium),
                ("candidate_medium", aligned_medium),
            ):
                record[key] += float(
                    np.sum(
                        values[selected],
                        dtype=np.float64,
                    )
                )

    result = {}

    for name, values in accumulators.items():
        pixels = values["pixels"]
        edges = values["edges"]

        minimum_edges = (
            64 if name == "eyes" else 256
        )

        available = (
            edges >= minimum_edges
            and values["reference_fine"] > 0
            and values["reference_medium"] > 0
        )

        if available:
            fine_ratio = (
                values["candidate_fine"]
                / values["reference_fine"]
            )

            medium_ratio = (
                values["candidate_medium"]
                / values["reference_medium"]
            )

            acutance_ratio = (
                fine_ratio
                / max(medium_ratio, 1e-6)
            )

        else:
            fine_ratio = None

            acutance_ratio = None

        result[name] = {
            "available": bool(available),
            "pixels": pixels,
            "edges": edges,
            "edge_ratio": fine_ratio,
            "acutance_ratio": acutance_ratio,
            "reference_noise": (
                values["reference_noise"]
                / max(pixels, 1)
            ),
            "candidate_noise": (
                values["candidate_noise"]
                / max(pixels, 1)
            ),
        }

    return result


def evaluate(
    candidate: np.ndarray,
    reference: np.ndarray,
    original: np.ndarray,
    faces: list,
    eyes: list,
    stage: str,
    orientation: int = 1,
) -> dict:
    regions = structural_metrics(
        candidate,
        reference,
        faces,
        eyes,
    )

    colour = colour_difference(
        candidate,
        original,
    )

    native_height, native_width = (
        original.shape[:2]
    )

    def native_grid(image):
        y = gray(image)

        y = cv2.resize(
            y,
            (native_width, native_height),
            interpolation=cv2.INTER_AREA,
        )

        if orientation == 2:
            y = cv2.flip(y, 1)

        elif orientation == 3:
            y = cv2.rotate(
                y,
                cv2.ROTATE_180,
            )

        elif orientation == 4:
            y = cv2.flip(y, 0)

        elif orientation == 5:
            y = cv2.transpose(y)

        elif orientation == 6:
            y = cv2.rotate(
                y,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            )

        elif orientation == 7:
            y = cv2.flip(
                cv2.transpose(y),
                -1,
            )

        elif orientation == 8:
            y = cv2.rotate(
                y,
                cv2.ROTATE_90_CLOCKWISE,
            )

        return blockiness(
            y,
            y.shape[1],
            y.shape[0],
        )

    reference_blocks = native_grid(
        reference
    )

    candidate_blocks = native_grid(
        candidate
    )

    failures = []

    overall = regions["all"]

    if not overall["available"]:
        failures.append(
            "insufficient_reference_edges"
        )

    else:
        if overall["edge_ratio"] < 1.018:
            failures.append(
                "overall_soft"
            )

        if overall["acutance_ratio"] < 1.004:
            failures.append(
                "insufficient_acutance"
            )

        if overall["edge_ratio"] > 1.38:
            failures.append(
                "excessive_sharpening"
            )

    fabric = regions["fabric"]

    if fabric["available"]:
        if fabric["edge_ratio"] < 1.020:
            failures.append(
                "fabric_soft"
            )

        if fabric["acutance_ratio"] < 1.002:
            failures.append(
                "fabric_acutance"
            )

    for name in ("face", "eyes"):
        region = regions[name]

        if region["available"]:
            if region["edge_ratio"] < 0.998:
                failures.append(
                    f"{name}_soft"
                )

            if region["edge_ratio"] > 1.20:
                failures.append(
                    f"{name}_oversharpened"
                )

    background = regions["background"]

    if background["pixels"] >= 1024:
        allowed_noise = (
            background["reference_noise"] * 1.20
            + 0.38
        )

        if (
            background["candidate_noise"]
            > allowed_noise
        ):
            failures.append(
                "background_noise"
            )

    if candidate_blocks > (
        reference_blocks * 1.20 + 0.12
    ):
        failures.append(
            "jpeg_blockiness"
        )

    if colour["mean_chroma"] > 1.50:
        failures.append(
            "mean_chroma_shift"
        )

    if colour["p95_chroma"] > 3.50:
        failures.append(
            "local_chroma_shift"
        )

    if abs(colour["brightness_shift"]) > 0.80:
        failures.append(
            "brightness_shift"
        )

    if colour["maximum_channel_shift"] > 1.00:
        failures.append(
            "white_balance_shift"
        )

    if colour["contrast_shift"] > 0.025:
        failures.append(
            "contrast_shift"
        )

    if colour["luma_mae"] > 3.25:
        failures.append(
            "luminance_difference"
        )

    report = {
        "stage": stage,
        "passed": not failures,
        "failures": failures,
        "regions": regions,
        "colour": colour,
        "reference_blockiness": reference_blocks,
        "candidate_blockiness": candidate_blocks,
    }

    log.info(
        "STUDIO_GATE stage=%s passed=%s "
        "failures=%s regions=%s colour=%s "
        "blocks=%.5f/%.5f",
        stage,
        not failures,
        failures,
        regions,
        colour,
        candidate_blocks,
        reference_blocks,
    )

    return report
