# syntax=docker/dockerfile:1

# ==========================================================
# Stage 1: Build the compact Real-ESRGAN ONNX model.
# PyTorch is not copied into the final runtime image.
# ==========================================================

FROM python:3.11-slim AS model-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    SR_MODEL_DIR=/build/weights \
    SR_CPU_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN python -m pip install \
        numpy==1.26.4 \
        Pillow==10.3.0 \
        opencv-python-headless==4.10.0.84 \
        python-dotenv==1.0.1 \
        psutil==5.9.8 \
        onnx==1.17.0 \
        onnxruntime==1.20.1

RUN python -m pip install \
        torch==2.6.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY core /build/core

RUN mkdir -p /build/weights /build/export

RUN curl -fL \
        --retry 4 \
        --retry-delay 3 \
        --connect-timeout 30 \
        --max-time 300 \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
        -o /build/weights/realesr-general-x4v3.pth \
    && curl -fL \
        --retry 4 \
        --retry-delay 3 \
        --connect-timeout 30 \
        --max-time 300 \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth \
        -o /build/weights/realesr-general-wdn-x4v3.pth

RUN python - <<'PY'
import numpy as np
import onnx
import onnxruntime as ort
import torch

from core.export_model import _load_model

torch.set_num_threads(1)

runtime, model, device = _load_model(0.20)

model = model.cpu().float().eval()

sample = torch.rand(
    1,
    3,
    48,
    48,
    dtype=torch.float32,
)

destination = (
    "/build/export/realesr-general-x4v3.onnx"
)

with torch.inference_mode():
    torch.onnx.export(
        model,
        sample,
        destination,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {
                2: "height",
                3: "width",
            },
            "output": {
                2: "output_height",
                3: "output_width",
            },
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

graph = onnx.load(destination)

onnx.checker.check_model(graph)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

session = ort.InferenceSession(
    destination,
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

for height, width in (
    (32, 32),
    (48, 65),
    (96, 112),
):
    test = torch.rand(
        1,
        3,
        height,
        width,
    )

    with torch.inference_mode():
        expected = model(test).numpy()

    actual = session.run(
        None,
        {"input": test.numpy()},
    )[0]

    assert actual.shape == (
        1,
        3,
        height * 4,
        width * 4,
    )

    assert np.isfinite(actual).all()

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.002,
        atol=0.002,
    )

    print(
        "ONNX export validated:",
        actual.shape,
    )

print("Real-ESRGAN ONNX model ready.")
PY


# ==========================================================
# Stage 2: Lightweight production runtime.
# No PyTorch runtime or PyTorch checkpoints.
# ==========================================================

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./

RUN python -m pip install \
        --no-cache-dir \
        -r requirements.txt \
    && python -m pip install \
        --no-cache-dir \
        onnxruntime==1.20.1

COPY . .

RUN mkdir -p \
        /app/sr_weights \
        /app/models \
        /tmp/imageenhancer

COPY --from=model-builder \
    /build/export/realesr-general-x4v3.onnx \
    /app/sr_weights/realesr-general-x4v3.onnx

RUN useradd \
        --create-home \
        --uid 1000 \
        appuser \
    && chown -R appuser:appuser \
        /app/models \
        /tmp/imageenhancer \
    && chmod -R a+rX \
        /app/sr_weights

ENV PORT=8000 \
    TMP_DIR=/tmp \
    ENGINE=opencv \
    RESOURCE_PROFILE=low \
    WORKERS=1 \
    SR_ENGINE=auto \
    SR_ONNX_MODEL=/app/sr_weights/realesr-general-x4v3.onnx \
    SR_CPU_THREADS=1 \
    SR_TILE_SIZE=80 \
    SR_TILE_PADDING=40 \
    SR_TILE_BLEND=6 \
    SR_MEMORY_LIMIT_MB=512 \
    SR_MODEL_MIN_FREE_MB=155 \
    SR_MAX_NATIVE_PIXELS=8000000 \
    SR_MAX_OUTPUT_PIXELS=15000000 \
    SR_JPEG_QUALITY=96 \
    SR_DETAIL_STRENGTH=0.60 \
    SR_GRAIN=0.22 \
    SR_FACE_RESTORE=auto \
    SR_FACE_MIN_FREE_MB=900 \
    SR_QUALITY_REGIONS=6 \
    JOB_TIMEOUT_SECONDS=600 \
    JOB_TIMEOUT_4K_SECONDS=1800 \
    JOB_TIMEOUT_8K_SECONDS=3600 \
    PROGRESS_INTERVAL_SECONDS=5

RUN python -m compileall \
        -q \
        /app/core \
        /app/handlers \
    && python - <<'PY'
import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

from core.detail_engine import DetailEngine
from core.super_resolution import save_jpeg

assert DetailEngine._dimensions(
    1207,
    1527,
    "4k",
) == (3035, 3840)

assert DetailEngine._dimensions(
    1527,
    1207,
    "4k",
) == (3840, 3035)

test = np.zeros(
    (128, 192, 3),
    dtype=np.uint8,
)

test[:, :, 1] = 90
test[:, :, 2] = 160

path = "/tmp/jpeg_sampling_check.jpg"

save_jpeg(test, path)

with Image.open(path) as image:
    assert image.size == (192, 128)
    assert JpegImagePlugin.get_sampling(image) == 0

print("JPEG 4:4:4 verification passed.")
print("4K dimension verification passed.")
PY

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=60s \
    --retries=3 \
    CMD curl -fsS \
        "http://127.0.0.1:${PORT}/health" \
        || exit 1

CMD ["python", "bot.py"]
