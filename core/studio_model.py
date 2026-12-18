"""
Isolated Real-ESRGAN x4plus inference.

Usage:

    python -m core.studio_model INPUT.npy OUTPUT.npy

Input:
    Native-resolution BGR uint8 image.

Output:
    Native 4x luminance uint8 image.

Progress:
    JSON messages on stdout.

Diagnostics:
    Logging on stderr.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys

from pathlib import Path

import cv2
import numpy as np
import psutil


log = logging.getLogger("studio-model")


def integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


TILE = max(
    48,
    min(512, integer("STUDIO_TILE_SIZE", 128)),
)

OVERLAP = max(
    8,
    min(
        TILE // 3,
        integer("STUDIO_TILE_OVERLAP", 24),
    ),
)

PADDING = max(
    12,
    min(
        96,
        integer("STUDIO_TILE_PADDING", 24),
    ),
)

THREADS = max(
    1,
    min(16, integer("STUDIO_CPU_THREADS", 2)),
)

MODEL_PATH = Path(
    os.getenv(
        "STUDIO_MODEL_PATH",
        "/app/sr_weights/RealESRGAN_x4plus.pth",
    )
)

DEVICE = os.getenv(
    "STUDIO_DEVICE",
    "cpu",
).strip().lower()

MODEL_MEMORY_MB = max(
    256,
    integer("STUDIO_MODEL_MEMORY_MB", 1200),
)


def emit(event: str, **fields) -> None:
    print(
        json.dumps(
            {
                "event": event,
                **fields,
            }
        ),
        flush=True,
    )


def check_memory() -> None:
    rss = (
        psutil.Process().memory_info().rss
        / 1048576
    )

    if rss > MODEL_MEMORY_MB:
        raise MemoryError(
            f"Model RSS {rss:.1f} MB exceeds "
            f"configured limit {MODEL_MEMORY_MB} MB."
        )


def build_model(torch):
    nn = torch.nn
    functional = torch.nn.functional

    class DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()

            for index in range(5):
                in_channels = 64 + 32 * index

                out_channels = (
                    64 if index == 4 else 32
                )

                setattr(
                    self,
                    f"conv{index + 1}",
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                    ),
                )

        def forward(self, x):
            features = [x]

            for index in range(1, 5):
                layer = getattr(
                    self,
                    f"conv{index}",
                )

                joined = (
                    features[0]
                    if len(features) == 1
                    else torch.cat(features, dim=1)
                )

                value = functional.leaky_relu(
                    layer(joined),
                    negative_slope=0.2,
                )

                features.append(value)

            result = self.conv5(
                torch.cat(features, dim=1)
            )

            return x + 0.2 * result

    class ResidualGroup(nn.Module):
        def __init__(self):
            super().__init__()

            self.rdb1 = DenseBlock()
            self.rdb2 = DenseBlock()
            self.rdb3 = DenseBlock()

        def forward(self, x):
            value = self.rdb1(x)
            value = self.rdb2(value)
            value = self.rdb3(value)

            return x + 0.2 * value

    class X4Plus(nn.Module):
        def __init__(self):
            super().__init__()

            self.conv_first = nn.Conv2d(
                3, 64, 3, padding=1
            )

            self.body = nn.Sequential(
                *[
                    ResidualGroup()
                    for _ in range(23)
                ]
            )

            self.conv_body = nn.Conv2d(
                64, 64, 3, padding=1
            )

            self.conv_up1 = nn.Conv2d(
                64, 64, 3, padding=1
            )

            self.conv_up2 = nn.Conv2d(
                64, 64, 3, padding=1
            )

            self.conv_hr = nn.Conv2d(
                64, 64, 3, padding=1
            )

            self.conv_last = nn.Conv2d(
                64, 3, 3, padding=1
            )

        def forward(self, x):
            first = self.conv_first(x)

            value = (
                first
                + self.conv_body(
                    self.body(first)
                )
            )

            for layer in (
                self.conv_up1,
                self.conv_up2,
            ):
                value = functional.interpolate(
                    value,
                    scale_factor=2,
                    mode="nearest",
                )

                value = functional.leaky_relu(
                    layer(value),
                    negative_slope=0.2,
                )

            value = functional.leaky_relu(
                self.conv_hr(value),
                negative_slope=0.2,
            )

            return self.conv_last(value)

    return X4Plus()


def load_model():
    import torch

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if MODEL_PATH.stat().st_size < 50_000_000:
        raise RuntimeError(
            "The x4plus checkpoint appears incomplete."
        )

    torch.set_num_threads(THREADS)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if DEVICE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )

        device = torch.device("cuda")

    elif DEVICE == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")

    else:
        device = torch.device("cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if "params_ema" in checkpoint:
        weights = checkpoint["params_ema"]

    elif "params" in checkpoint:
        weights = checkpoint["params"]

    else:
        weights = checkpoint

    model = build_model(torch)

    model.load_state_dict(
        weights,
        strict=True,
    )

    del checkpoint
    del weights

    model.eval()
    model.to(device)

    if device.type == "cuda":
        model.half()

    check_memory()

    log.info(
        "X4PLUS_READY device=%s tile=%d "
        "overlap=%d padding=%d",
        device,
        TILE,
        OVERLAP,
        PADDING,
    )

    return torch, model, device


def starts(length: int) -> list[int]:
    if length <= TILE:
        return [0]

    stride = TILE - OVERLAP

    result = list(
        range(
            0,
            length - TILE + 1,
            stride,
        )
    )

    last = length - TILE

    if result[-1] != last:
        result.append(last)

    return result


def feather(
    length: int,
    left: int,
    right: int,
) -> np.ndarray:
    weights = np.ones(
        length,
        dtype=np.float32,
    )

    if left > 0:
        position = (
            np.arange(
                left,
                dtype=np.float32,
            )
            + 0.5
        ) / left

        weights[:left] *= (
            0.5
            - 0.5 * np.cos(
                np.pi * position
            )
        )

    if right > 0:
        position = (
            np.arange(
                right,
                dtype=np.float32,
            )
            + 0.5
        ) / right

        weights[-right:] *= (
            0.5
            + 0.5 * np.cos(
                np.pi * position
            )
        )

    return weights


def predict(
    tile: np.ndarray,
    torch,
    model,
    device,
) -> np.ndarray:
    rgb = cv2.cvtColor(
        tile,
        cv2.COLOR_BGR2RGB,
    )

    tensor = torch.from_numpy(
        np.ascontiguousarray(
            rgb.transpose(2, 0, 1)
        )
    )

    tensor = (
        tensor.unsqueeze(0)
        .to(device)
        .float()
        .div_(255.0)
    )

    if device.type == "cuda":
        tensor = tensor.half()

    with torch.inference_mode():
        result = model(tensor)

        y = (
            result[0, 0].float() * 0.299
            + result[0, 1].float() * 0.587
            + result[0, 2].float() * 0.114
        )

        y = (
            y.clamp(0.0, 1.0)
            .mul(255.0)
            .cpu()
            .numpy()
        )

    expected = (
        tile.shape[0] * 4,
        tile.shape[1] * 4,
    )

    if y.shape != expected:
        raise RuntimeError(
            f"Unexpected prediction shape {y.shape}."
        )

    if not np.isfinite(y).all():
        raise RuntimeError(
            "Non-finite neural prediction."
        )

    return y


def run(
    input_path: str,
    output_path: str,
) -> None:
    cv2.setNumThreads(1)

    image = np.load(
        input_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
    ):
        raise ValueError(
            "Invalid neural input."
        )

    height, width = image.shape[:2]

    torch, model, device = load_model()

    xs = starts(width)
    ys = starts(height)

    total = len(xs) * len(ys)
    completed = 0

    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.uint8,
        shape=(height * 4, width * 4),
    )

    emit(
        "tiles",
        completed=0,
        total=total,
    )

    previous_sum = None
    previous_weight = None
    previous_y = 0

    for yi, y0 in enumerate(ys):
        y1 = min(height, y0 + TILE)

        top_overlap = (
            max(
                0,
                ys[yi - 1] + TILE - y0,
            )
            if yi > 0
            else 0
        )

        bottom_overlap = (
            max(
                0,
                y1 - ys[yi + 1],
            )
            if yi + 1 < len(ys)
            else 0
        )

        row_height = (y1 - y0) * 4

        row_sum = np.zeros(
            (row_height, width * 4),
            dtype=np.float32,
        )

        row_weight = np.zeros_like(
            row_sum
        )

        wy = feather(
            row_height,
            top_overlap * 4,
            bottom_overlap * 4,
        )

        if previous_sum is not None:
            offset = (y0 - previous_y) * 4

            remaining = (
                previous_sum.shape[0]
                - offset
            )

            if remaining > 0:
                row_sum[:remaining] += (
                    previous_sum[offset:]
                )

                row_weight[:remaining] += (
                    previous_weight[offset:]
                )

            del previous_sum
            del previous_weight

        for xi, x0 in enumerate(xs):
            check_memory()

            x1 = min(width, x0 + TILE)

            px0 = max(0, x0 - PADDING)
            py0 = max(0, y0 - PADDING)

            px1 = min(width, x1 + PADDING)
            py1 = min(height, y1 + PADDING)

            tile = np.ascontiguousarray(
                image[py0:py1, px0:px1]
            )

            prediction = predict(
                tile,
                torch,
                model,
                device,
            )

            core = prediction[
                (y0 - py0) * 4:
                (y1 - py0) * 4,
                (x0 - px0) * 4:
                (x1 - px0) * 4,
            ]

            left_overlap = (
                max(
                    0,
                    xs[xi - 1] + TILE - x0,
                )
                if xi > 0
                else 0
            )

            right_overlap = (
                max(
                    0,
                    x1 - xs[xi + 1],
                )
                if xi + 1 < len(xs)
                else 0
            )

            wx = feather(
                core.shape[1],
                left_overlap * 4,
                right_overlap * 4,
            )

            weight = (
                wy[:, None]
                * wx[None, :]
            )

            section = slice(
                x0 * 4,
                x1 * 4,
            )

            row_sum[:, section] += (
                core * weight
            )

            row_weight[:, section] += weight

            del prediction
            del tile
            del core
            del weight

            completed += 1

            emit(
                "tiles",
                completed=completed,
                total=total,
            )

        if yi + 1 < len(ys):
            finish = ys[yi + 1] * 4

        else:
            finish = height * 4

        begin = y0 * 4
        count = finish - begin

        if count > 0:
            weights = row_weight[:count]

            if np.any(weights <= 0.0):
                raise RuntimeError(
                    "Uncovered neural output pixels."
                )

            reconstructed = (
                row_sum[:count]
                / weights
            )

            output[begin:finish] = np.clip(
                np.rint(reconstructed),
                0,
                255,
            ).astype(np.uint8)

            del reconstructed

        previous_sum = row_sum
        previous_weight = row_weight
        previous_y = y0

    output.flush()

    del output

    emit(
        "complete",
        width=width * 4,
        height=height * 4,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    if len(sys.argv) != 3:
        log.error(
            "Expected input and output NPY paths."
        )
        return 2

    try:
        run(
            sys.argv[1],
            sys.argv[2],
        )

        return 0

    except Exception:
        log.exception(
            "X4PLUS_INFERENCE_FAILED"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
