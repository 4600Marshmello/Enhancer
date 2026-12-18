"""
Real-photograph verification for Studio 4K.

Run from repository root:

    python tests/verify_studio4k.py \
        samples/input.jpg \
        samples/results

Optional:

    python tests/verify_studio4k.py \
        samples/input.jpg \
        samples/results \
        --fallback
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT),
)


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input",
        type=Path,
    )

    parser.add_argument(
        "output_directory",
        type=Path,
    )

    parser.add_argument(
        "--fallback",
        action="store_true",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    if args.fallback:
        os.environ["STUDIO_NEURAL"] = "0"

    import cv2
    import numpy as np

    from PIL import (
        Image,
        JpegImagePlugin,
    )

    from core import studio_quality as quality

    from core.studio4k import (
        detect_regions,
        dimensions,
        enhance_4k,
        orient,
        read_source,
        remove_artifacts,
        save_candidate,
        srgb_profile,
    )

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    if not args.input.is_file():
        raise FileNotFoundError(
            args.input
        )

    output = args.output_directory

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_copy = (
        output
        / (
            "original"
            + args.input.suffix.lower()
        )
    )

    if (
        original_copy.resolve()
        != args.input.resolve()
    ):
        shutil.copy2(
            args.input,
            original_copy,
        )

    final_path = output / "studio_4k.jpg"

    reference_path = (
        output
        / "deblocked_reference.jpg"
    )

    comparison_path = (
        output
        / "comparison.jpg"
    )

    report_path = (
        output
        / "quality_report.json"
    )

    result = enhance_4k(
        str(args.input),
        str(final_path),
    )

    (
        native,
        is_jpeg,
        orientation,
        exif,
        dpi,
    ) = read_source(
        str(args.input)
    )

    native_blockiness = quality.blockiness(
        native,
        native.shape[1],
        native.shape[0],
    )

    cleaned = remove_artifacts(
        native,
        is_jpeg,
    )

    cleaned_blockiness = quality.blockiness(
        cleaned,
        cleaned.shape[1],
        cleaned.shape[0],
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

    target_width, target_height = dimensions(
        width,
        height,
    )

    reference = cv2.resize(
        cleaned,
        (target_width, target_height),
        interpolation=cv2.INTER_LANCZOS4,
    )

    faces, eyes = detect_regions(
        cleaned,
        target_width,
        target_height,
    )

    profile = srgb_profile()

    save_candidate(
        reference,
        str(reference_path),
        exif,
        dpi,
        profile,
    )

    final = cv2.imread(
        str(final_path),
        cv2.IMREAD_COLOR
        | cv2.IMREAD_IGNORE_ORIENTATION,
    )

    if final is None:
        raise RuntimeError(
            "Cannot reopen the final photograph."
        )

    if final.shape[:2] != (
        target_height,
        target_width,
    ):
        raise AssertionError(
            "Incorrect decoded output dimensions."
        )

    report = quality.evaluate(
        final,
        reference,
        original,
        faces,
        eyes,
        stage="independent_verification",
        orientation=orientation,
    )

    with Image.open(final_path) as photo:
        if photo.format != "JPEG":
            raise AssertionError(
                "Not a JPEG."
            )

        if max(photo.size) != 3840:
            raise AssertionError(
                "Incorrect long-side resolution."
            )

        if JpegImagePlugin.get_sampling(photo) != 0:
            raise AssertionError(
                "JPEG chroma sampling is not 4:4:4."
            )

        if not photo.info.get("icc_profile"):
            raise AssertionError(
                "Missing sRGB profile."
            )

        with Image.open(
            reference_path
        ) as reference_photo:
            if (
                photo.quantization
                != reference_photo.quantization
            ):
                raise AssertionError(
                    "JPEG quantization tables differ "
                    "from quality 98."
                )

    crop_size = min(
        640,
        target_width,
        target_height,
    )

    best_score = -1.0

    best_coordinates = (0, 0)

    step = max(
        1,
        crop_size // 2,
    )

    reference_y = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY,
    )

    for y in range(
        0,
        target_height - crop_size + 1,
        step,
    ):
        for x in range(
            0,
            target_width - crop_size + 1,
            step,
        ):
            crop = reference_y[
                y:y + crop_size,
                x:x + crop_size,
            ]

            softened = cv2.GaussianBlur(
                crop,
                (0, 0),
                0.85,
            )

            gx = cv2.Sobel(
                softened,
                cv2.CV_32F,
                1,
                0,
                ksize=3,
            )

            gy = cv2.Sobel(
                softened,
                cv2.CV_32F,
                0,
                1,
                ksize=3,
            )

            magnitude = cv2.magnitude(
                gx,
                gy,
            )

            score = float(
                np.mean(
                    np.minimum(
                        magnitude,
                        80.0,
                    )
                )
            )

            if score > best_score:
                best_score = score

                best_coordinates = (
                    x,
                    y,
                )

    x, y = best_coordinates

    reference_crop = reference[
        y:y + crop_size,
        x:x + crop_size,
    ].copy()

    final_crop = final[
        y:y + crop_size,
        x:x + crop_size,
    ].copy()

    comparison = np.concatenate(
        [
            reference_crop,
            final_crop,
        ],
        axis=1,
    )

    labels = np.full(
        (
            62,
            comparison.shape[1],
            3,
        ),
        28,
        dtype=np.uint8,
    )

    cv2.putText(
        labels,
        "Deblocked Lanczos",
        (15, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        labels,
        "Studio 4K",
        (crop_size + 15, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    comparison = np.concatenate(
        [
            labels,
            comparison,
        ],
        axis=0,
    )

    comparison_rgb = cv2.cvtColor(
        comparison,
        cv2.COLOR_BGR2RGB,
    )

    with Image.fromarray(
        comparison_rgb
    ) as photo:
        photo.save(
            comparison_path,
            format="JPEG",
            quality=98,
            subsampling=0,
            icc_profile=profile,
        )

    full_report = {
        "input": str(args.input),
        "output": str(final_path),
        "engine": result.engine,
        "elapsed_seconds": result.elapsed,
        "resolution": [
            result.width,
            result.height,
        ],
        "jpeg_quality": 98,
        "sampling": "4:4:4",
        "colour_space": "sRGB",
        "native_blockiness": native_blockiness,
        "cleaned_blockiness": cleaned_blockiness,
        "comparison_crop": {
            "x": x,
            "y": y,
            "size": crop_size,
        },
        "pipeline": result.extras,
        "independent_verification": report,
    }

    report_path.write_text(
        json.dumps(
            full_report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            full_report,
            indent=2,
        )
    )

    if not report["passed"]:
        raise AssertionError(
            "Independent quality verification failed."
        )

    if not result.extras["quality_verified"]:
        raise AssertionError(
            "Pipeline verification was not completed."
        )

    print()
    print("PASS: final JPEG dimensions verified.")
    print("PASS: JPEG Q98 quantization verified.")
    print("PASS: JPEG 4:4:4 sampling verified.")
    print("PASS: embedded colour profile verified.")
    print("PASS: clean-image quality gate passed.")
    print("PASS: decoded JPEG quality gate passed.")
    print("PASS: deblocked-reference comparison passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
