"""
Regression tests for the texture-first enhancement engine.

Run from the repository root:

    python -m unittest discover -s tests -p "test_detail.py" -v
"""

from __future__ import annotations

import unittest

from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from core import detail
from core import natural


def make_analysis(
    image: np.ndarray,
    image_type: str = "landscape",
    noise: float = 0.35,
):
    height, width = image.shape[:2]

    return SimpleNamespace(
        width=width,
        height=height,
        analysis_width=width,
        analysis_height=height,
        image_type=image_type,
        noise=noise,
        blockiness=1.0,
        sharpness=180.0,
        faces=[],
        eyes=[],
        background=None,
    )


def make_texture(
    width: int = 256,
    height: int = 256,
) -> np.ndarray:
    y, x = np.indices(
        (height, width),
        dtype=np.float32,
    )

    texture = (
        11.0 * np.sin(x * 1.35)
        + 8.0 * np.sin(y * 1.10)
        + 4.0 * np.sin((x + y) * 0.70)
    )

    luminance = np.clip(
        120.0 + texture,
        0,
        255,
    ).astype(np.uint8)

    return np.stack(
        [
            luminance - 20,
            luminance,
            luminance + 25,
        ],
        axis=2,
    )


class DetailTests(unittest.TestCase):

    def test_original_dimensions(self):
        image = make_texture(
            width=321,
            height=237,
        )

        analysis = make_analysis(image)

        output = detail.enhance(
            image,
            analysis,
            mode="enhance",
        )

        self.assertEqual(
            output.shape,
            image.shape,
        )

        self.assertEqual(
            output.dtype,
            np.uint8,
        )

    def test_input_not_modified(self):
        image = make_texture()

        original = image.copy()

        analysis = make_analysis(image)

        detail.enhance(
            image,
            analysis,
            mode="auto",
        )

        np.testing.assert_array_equal(
            image,
            original,
        )

    def test_flat_image_unchanged(self):
        image = np.full(
            (180, 260, 3),
            (75, 120, 185),
            dtype=np.uint8,
        )

        analysis = make_analysis(image)

        result = detail.enhance(
            image,
            analysis,
            mode="enhance",
        )

        np.testing.assert_array_equal(
            image,
            result,
        )

    def test_black_preserved(self):
        image = np.zeros(
            (128, 128, 3),
            dtype=np.uint8,
        )

        analysis = make_analysis(image)

        result = detail.enhance(
            image,
            analysis,
        )

        np.testing.assert_array_equal(
            image,
            result,
        )

    def test_white_preserved(self):
        image = np.full(
            (128, 128, 3),
            255,
            dtype=np.uint8,
        )

        analysis = make_analysis(image)

        result = detail.enhance(
            image,
            analysis,
        )

        np.testing.assert_array_equal(
            image,
            result,
        )

    def test_colour_differences_preserved(self):
        image = make_texture()

        analysis = make_analysis(image)

        result = detail.enhance(
            image,
            analysis,
            mode="enhance",
        )

        source = image.astype(np.int16)
        output = result.astype(np.int16)

        np.testing.assert_array_equal(
            source[..., 2] - source[..., 1],
            output[..., 2] - output[..., 1],
        )

        np.testing.assert_array_equal(
            source[..., 1] - source[..., 0],
            output[..., 1] - output[..., 0],
        )

    def test_texture_response(self):
        image = make_texture()

        analysis = make_analysis(image)

        config = SimpleNamespace(
            SHARPEN_AMOUNT=0.85,
            SHARPEN_RADIUS=1.0,
            DENOISE_STRENGTH=3.0,
        )

        with patch.object(
            detail,
            "settings",
            config,
        ):
            result = detail.enhance(
                image,
                analysis,
                mode="enhance",
            )

        source_y = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        result_y = cv2.cvtColor(
            result,
            cv2.COLOR_BGR2GRAY,
        )

        source_energy = cv2.Laplacian(
            source_y,
            cv2.CV_32F,
        ).var()

        result_energy = cv2.Laplacian(
            result_y,
            cv2.CV_32F,
        ).var()

        self.assertGreater(
            result_energy,
            source_energy,
        )

    def test_zero_sharpening(self):
        image = make_texture()

        analysis = make_analysis(image)

        config = SimpleNamespace(
            SHARPEN_AMOUNT=0.0,
            SHARPEN_RADIUS=1.0,
            DENOISE_STRENGTH=0.0,
        )

        with patch.object(
            detail,
            "settings",
            config,
        ):
            result = detail.enhance(
                image,
                analysis,
                mode="enhance",
            )

        np.testing.assert_array_equal(
            result,
            image,
        )

    def test_luminance_headroom(self):
        image = np.array(
            [
                [
                    [250, 100, 80],
                    [0, 50, 90],
                    [20, 200, 255],
                ]
            ],
            dtype=np.uint8,
        )

        delta = np.array(
            [[50.0, -30.0, 40.0]],
            dtype=np.float32,
        )

        result = detail._apply_luminance_delta(
            image,
            delta,
        )

        expected = np.array(
            [
                [
                    [255, 105, 85],
                    [0, 50, 90],
                    [20, 200, 255],
                ]
            ],
            dtype=np.uint8,
        )

        np.testing.assert_array_equal(
            result,
            expected,
        )

    def test_small_image(self):
        image = np.full(
            (2, 2, 3),
            100,
            dtype=np.uint8,
        )

        analysis = make_analysis(image)

        result = detail.enhance(
            image,
            analysis,
        )

        np.testing.assert_array_equal(
            result,
            image,
        )

    def test_invalid_dtype(self):
        image = np.zeros(
            (48, 48, 3),
            dtype=np.float32,
        )

        analysis = make_analysis(image)

        with self.assertRaises(ValueError):
            detail.enhance(
                image,
                analysis,
            )

    def test_invalid_shape(self):
        image = np.zeros(
            (48, 48),
            dtype=np.uint8,
        )

        analysis = make_analysis(image)

        with self.assertRaises(ValueError):
            detail.enhance(
                image,
                analysis,
            )

    def test_neural_fusion_dimensions(self):
        image = make_texture()

        neural = image.copy()

        result = detail.fuse_upscale(
            reference=image,
            neural=neural,
            image_type="portrait",
            noise=0.5,
        )

        self.assertEqual(
            result.shape,
            image.shape,
        )

        self.assertEqual(
            result.dtype,
            np.uint8,
        )

    def test_neural_colour_preservation(self):
        image = make_texture()

        neural = image.copy()

        neural[..., 2] = 220
        neural[..., 0] = 30

        result = detail.fuse_upscale(
            reference=image,
            neural=neural,
            image_type="portrait",
            noise=0.5,
        )

        source = image.astype(np.int16)
        output = result.astype(np.int16)

        np.testing.assert_array_equal(
            source[..., 2] - source[..., 0],
            output[..., 2] - output[..., 0],
        )

    def test_neural_flat_regions(self):
        reference = np.full(
            (128, 128, 3),
            120,
            dtype=np.uint8,
        )

        neural = np.full(
            (128, 128, 3),
            180,
            dtype=np.uint8,
        )

        result = detail.fuse_upscale(
            reference=reference,
            neural=neural,
            image_type="portrait",
            noise=0.0,
        )

        np.testing.assert_array_equal(
            result,
            reference,
        )

    def test_neural_dimension_mismatch(self):
        reference = make_texture(
            128,
            128,
        )

        neural = make_texture(
            256,
            256,
        )

        with self.assertRaises(ValueError):
            detail.fuse_upscale(
                reference,
                neural,
            )

    def test_interpolation_refinement(self):
        image = make_texture()

        result = detail.fuse_upscale(
            reference=image,
            neural=None,
            image_type="landscape",
            noise=0.5,
        )

        self.assertEqual(
            result.shape,
            image.shape,
        )

        self.assertEqual(
            result.dtype,
            np.uint8,
        )

    def test_tile_consistency(self):
        image = make_texture(
            width=811,
            height=701,
        )

        analysis = make_analysis(image)

        with patch.object(
            detail,
            "TILE_SIZE",
            160,
        ):
            result_small = detail.enhance(
                image,
                analysis,
                mode="enhance",
            )

        with patch.object(
            detail,
            "TILE_SIZE",
            1024,
        ):
            result_large = detail.enhance(
                image,
                analysis,
                mode="enhance",
            )

        difference = np.abs(
            result_small.astype(np.int16)
            - result_large.astype(np.int16)
        )

        self.assertLessEqual(
            int(difference.max()),
            1,
        )

    def test_colour_mode_delegation(self):
        image = make_texture()

        analysis = make_analysis(image)

        with patch.object(
            natural,
            "enhance",
            return_value=image.copy(),
        ) as mocked:

            detail.enhance(
                image,
                analysis,
                mode="colour",
            )

            mocked.assert_called_once_with(
                image,
                analysis,
                mode="colour",
            )

    def test_denoise_mode_delegation(self):
        image = make_texture()

        analysis = make_analysis(image)

        with patch.object(
            natural,
            "enhance",
            return_value=image.copy(),
        ) as mocked:

            detail.enhance(
                image,
                analysis,
                mode="denoise",
            )

            mocked.assert_called_once_with(
                image,
                analysis,
                mode="denoise",
            )


if __name__ == "__main__":
    unittest.main()
