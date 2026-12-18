"""
Build-time only: PyTorch Real-ESRGAN loader used by the Dockerfile to export
the compact general-x4v3 network to ONNX.

PyTorch is NOT installed in the runtime image, so nothing at runtime may import
this module. The architecture is defined inline (identical to basicsr's
SRVGGNetCompact) so the build stage needs only ``torch``.

The Dockerfile calls::

    runtime, model, device = _load_model(0.20)

``denoise_strength`` follows Real-ESRGAN's DNI convention for
realesr-general-x4v3: the weights of ``realesr-general-x4v3.pth`` are blended
with ``realesr-general-wdn-x4v3.pth`` using
``[denoise_strength, 1 - denoise_strength]``. 1.0 keeps the general model
(more detail); 0.0 is the fully denoised variant.
"""

from __future__ import annotations

import os

from pathlib import Path


WEIGHT_DIR = Path(
    os.getenv("SR_MODEL_DIR", "/build/weights")
)

GENERAL_WEIGHTS = "realesr-general-x4v3.pth"
DENOISE_WEIGHTS = "realesr-general-wdn-x4v3.pth"


def _build_network():
    import torch.nn as nn
    import torch.nn.functional as F

    class SRVGGNetCompact(nn.Module):
        def __init__(
            self,
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_conv=32,
            upscale=4,
        ):
            super().__init__()

            self.upscale = upscale

            body = [
                nn.Conv2d(num_in_ch, num_feat, 3, 1, 1),
                nn.PReLU(num_parameters=num_feat),
            ]

            for _ in range(num_conv):
                body.append(
                    nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                )
                body.append(
                    nn.PReLU(num_parameters=num_feat)
                )

            body.append(
                nn.Conv2d(
                    num_feat,
                    num_out_ch * upscale * upscale,
                    3,
                    1,
                    1,
                )
            )

            # Keep the "body.N" state_dict keys used by the checkpoints.
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x

            for layer in self.body:
                out = layer(out)

            out = self.upsampler(out)

            base = F.interpolate(
                x,
                scale_factor=self.upscale,
                mode="nearest",
            )

            return out + base

    return SRVGGNetCompact()


def _state_dict(path: Path):
    import torch

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {path}"
        )

    checkpoint = torch.load(
        str(path),
        map_location="cpu",
        weights_only=True,
    )

    for key in ("params_ema", "params"):
        if key in checkpoint:
            return checkpoint[key]

    return checkpoint


def _load_model(denoise_strength: float = 0.20):
    """
    Return ``(runtime, model, device)`` for ONNX export.

    The model is a CPU float32 SRVGGNetCompact (x4) in eval mode.
    """

    import torch

    strength = float(
        min(1.0, max(0.0, denoise_strength))
    )

    general = _state_dict(WEIGHT_DIR / GENERAL_WEIGHTS)

    if strength >= 1.0:
        weights = general

    else:
        denoise = _state_dict(WEIGHT_DIR / DENOISE_WEIGHTS)

        if general.keys() != denoise.keys():
            raise RuntimeError(
                "Real-ESRGAN checkpoints have different layers "
                "and cannot be blended."
            )

        weights = {
            key: (
                strength * general[key]
                + (1.0 - strength) * denoise[key]
            )
            for key in general
        }

    model = _build_network()

    model.load_state_dict(weights, strict=True)

    device = torch.device("cpu")

    model = model.to(device).float().eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return "pytorch", model, device
