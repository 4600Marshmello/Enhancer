# syntax=docker/dockerfile:1

# ==========================================================
# STAGE 1 — Export compact Real-ESRGAN to ONNX
# ==========================================================

FROM python:3.11-slim AS model-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    SR_MODEL_DIR=/build/weights \
    SR_CPU_THREADS=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------------
# Build-time dependencies
# ----------------------------------------------------------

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

RUN mkdir -p \
        /build/weights \
        /build/export

# ----------------------------------------------------------
# Confirm the model export implementation exists
# ----------------------------------------------------------

RUN python - <<'PY'
from pathlib import Path
import ast

path = Path("/build/core/export_model.py")

print("Checking model exporter:", path)

if not path.is_file():
    raise FileNotFoundError(
        "Missing core/export_model.py. "
        "Rename the previous PyTorch-based "
        "core/super_resolution.py to core/export_model.py."
    )

source = path.read_text(encoding="utf-8")

tree = ast.parse(
    source,
    filename=str(path),
)

functions = {
    node.name
    for node in tree.body
    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    )
}

if "_load_model" not in functions:
    raise RuntimeError(
        "core/export_model.py does not contain _load_model(). "
        "It must contain the previous PyTorch model implementation."
    )

print("Model exporter verified successfully.")
PY

# ----------------------------------------------------------
# Download official model checkpoints
# ----------------------------------------------------------

RUN curl -fL \
        --retry 5 \
        --retry-delay 3 \
        --connect-timeout 30 \
        --max-time 300 \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
        -o /build/weights/realesr-general-x4v3.pth \
    && curl -fL \
        --retry 5 \
        --retry-delay 3 \
        --connect-timeout 30 \
        --max-time 300 \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth \
        -o /build/weights/realesr-general-wdn-x4v3.pth

# ----------------------------------------------------------
# Verify downloaded checkpoint sizes
# ----------------------------------------------------------

RUN python - <<'PY'
from pathlib import Path

directory = Path("/build/weights")

filenames = [
    "realesr-general-x4v3.pth",
    "realesr-general-wdn-x4v3.pth",
]

for filename in filenames:
    path = directory / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {filename}"
        )

    size = path.stat().st_size

    print(
        f"Checkpoint: {filename}, "
        f"size: {size:,} bytes"
    )

    if size < 3_000_000:
        raise RuntimeError(
            f"Incomplete checkpoint: {filename}"
        )

print("All checkpoints downloaded successfully.")
PY

# ----------------------------------------------------------
# Export and validate ONNX model
# ----------------------------------------------------------

RUN python - <<'PY'
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch

print("Loading Real-ESRGAN exporter...")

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

print("Exporting compact Real-ESRGAN model...")

with torch.inference_mode():
    torch.onnx.export(
        model,
        sample,
        destination,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {
                2: "input_height",
                3: "input_width",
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

if not os.path.isfile(destination):
    raise RuntimeError(
        "ONNX export did not create the model file."
    )

print("Checking ONNX model structure...")

graph = onnx.load(destination)

onnx.checker.check_model(graph)

options = ort.SessionOptions()

options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

options.execution_mode = (
    ort.ExecutionMode.ORT_SEQUENTIAL
)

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

    expected_shape = (
        1,
        3,
        height * 4,
        width * 4,
    )

    if actual.shape != expected_shape:
        raise RuntimeError(
            f"Incorrect ONNX output shape. "
            f"Expected {expected_shape}, "
            f"received {actual.shape}."
        )

    if not np.isfinite(actual).all():
        raise RuntimeError(
            "ONNX model generated invalid output values."
        )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.002,
        atol=0.002,
    )

    print(
        "ONNX inference verified:",
        actual.shape,
    )

print(
    "ONNX model size:",
    os.path.getsize(destination),
    "bytes",
)

print("Real-ESRGAN ONNX export completed successfully.")
PY


# ==========================================================
# STAGE 2 — Lightweight production runtime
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

WORKDIR /app

# ----------------------------------------------------------
# Runtime system dependencies
# ----------------------------------------------------------

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------------
# Python runtime dependencies
# ----------------------------------------------------------

COPY requirements.txt /app/requirements.txt

RUN python -m pip install \
        --no-cache-dir \
        -r /app/requirements.txt \
        onnxruntime==1.20.1

# ----------------------------------------------------------
# Copy application
# ----------------------------------------------------------

COPY . /app

RUN mkdir -p \
        /app/sr_weights \
        /app/models \
        /tmp/imageenhancer

# ----------------------------------------------------------
# Copy only the exported ONNX model.
# PyTorch is not installed in this runtime stage.
# ----------------------------------------------------------

COPY --from=model-builder \
    /build/export/realesr-general-x4v3.onnx \
    /app/sr_weights/realesr-general-x4v3.onnx

# ----------------------------------------------------------
# Default runtime configuration
# ----------------------------------------------------------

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
    LONG_SIDE_4K=3840 \
    LONG_SIDE_8K=7680 \
    JOB_TIMEOUT_SECONDS=600 \
    JOB_TIMEOUT_4K_SECONDS=1800 \
    JOB_TIMEOUT_8K_SECONDS=3600 \
    QUEUE_TIMEOUT_SECONDS=1800 \
    PROGRESS_INTERVAL_SECONDS=5

# ==========================================================
# VALIDATION 1 — Required application files
# ==========================================================

RUN python - <<'PY'
from pathlib import Path

root = Path("/app")

required = [
    "bot.py",
    "core/base.py",
    "core/info.py",
    "core/opencv.py",
    "core/natural.py",
    "core/enhancer.py",
    "core/detail_engine.py",
    "core/super_resolution.py",
    "core/export_model.py",
    "core/progress_worker.py",
    "core/queue.py",
    "core/database.py",
    "handlers/callbacks.py",
    "handlers/job_control.py",
    "handlers/photo.py",
    "sr_weights/realesr-general-x4v3.onnx",
]

missing = []

for relative in required:
    path = root / relative

    if not path.is_file():
        missing.append(relative)
        print("MISSING:", relative)

    elif path.stat().st_size == 0:
        missing.append(relative)
        print("EMPTY:", relative)

    else:
        print("FOUND:", relative)

if missing:
    raise RuntimeError(
        "Required files missing or empty: "
        + ", ".join(missing)
    )

print("All required application files verified.")
PY

# ==========================================================
# VALIDATION 2 — Python syntax checking
# ==========================================================

RUN python - <<'PY'
import sys
import traceback
import tokenize

from pathlib import Path

root = Path("/app")

directories = [
    "core",
    "handlers",
    "plugins",
    "webapp",
]

files = [root / "bot.py"]

for directory in directories:
    path = root / directory

    if path.is_dir():
        files.extend(
            sorted(path.rglob("*.py"))
        )

failures = []

print("Starting Python syntax verification...")

for path in files:
    try:
        with tokenize.open(path) as handle:
            source = handle.read()

        compile(
            source,
            str(path),
            "exec",
        )

        print(
            "SYNTAX OK:",
            path.relative_to(root),
        )

    except Exception as exc:
        failures.append(
            (str(path), str(exc))
        )

        print(
            "\n========== PYTHON SOURCE ERROR ==========",
            file=sys.stderr,
        )

        print(
            f"FILE: {path}",
            file=sys.stderr,
        )

        traceback.print_exc()

        print(
            "=========================================\n",
            file=sys.stderr,
        )

if failures:
    print(
        "Python syntax verification failed:",
        file=sys.stderr,
    )

    for filename, error in failures:
        print(
            f"{filename}: {error}",
            file=sys.stderr,
        )

    sys.exit(1)

print(
    f"Python syntax verification passed: "
    f"{len(files)} files."
)
PY

# ==========================================================
# VALIDATION 3 — Runtime dependency imports
# ==========================================================

RUN python - <<'PY'
import importlib
import sys
import traceback

modules = [
    "cv2",
    "numpy",
    "PIL",
    "psutil",
    "onnxruntime",
    "fastapi",
    "uvicorn",
    "pyrogram",
    "motor",
    "pymongo",
    "dotenv",
]

failed = []

for name in modules:
    try:
        module = importlib.import_module(name)

        version = getattr(
            module,
            "__version__",
            "installed",
        )

        print(
            f"DEPENDENCY OK: {name} {version}"
        )

    except Exception:
        failed.append(name)

        print(
            f"DEPENDENCY FAILED: {name}",
            file=sys.stderr,
        )

        traceback.print_exc()

if failed:
    raise RuntimeError(
        "Missing or incompatible dependencies: "
        + ", ".join(failed)
    )

print("All runtime dependencies verified.")
PY

# ==========================================================
# VALIDATION 4 — ONNX model availability and CPU inference
# ==========================================================

RUN python - <<'PY'
import os

from pathlib import Path

import numpy as np
import onnxruntime as ort

path = Path(
    os.environ["SR_ONNX_MODEL"]
)

if not path.is_file():
    raise FileNotFoundError(
        f"Missing ONNX model: {path}"
    )

if path.stat().st_size < 1_000_000:
    raise RuntimeError(
        "The ONNX model appears incomplete."
    )

options = ort.SessionOptions()

options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

session = ort.InferenceSession(
    str(path),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name

sample = np.zeros(
    (1, 3, 16, 16),
    dtype=np.float32,
)

result = session.run(
    None,
    {input_name: sample},
)[0]

expected = (1, 3, 64, 64)

if result.shape != expected:
    raise RuntimeError(
        f"Invalid ONNX runtime output: "
        f"expected {expected}, got {result.shape}"
    )

if not np.isfinite(result).all():
    raise RuntimeError(
        "ONNX runtime returned invalid output values."
    )

print("ONNX CPU inference passed.")
print("Model:", path.name)
print("Output dimensions:", result.shape)
PY

# ==========================================================
# VALIDATION 5 — Independent JPEG 4:4:4 encoder test
# ==========================================================

RUN python - <<'PY'
import io

import numpy as np

from PIL import Image, JpegImagePlugin

test = np.zeros(
    (128, 192, 3),
    dtype=np.uint8,
)

test[:, :, 0] = 160
test[:, :, 1] = 90
test[:, :, 2] = 25

buffer = io.BytesIO()

with Image.fromarray(test) as photo:
    photo.save(
        buffer,
        format="JPEG",
        quality=96,
        subsampling=0,
        optimize=True,
        progressive=False,
    )

buffer.seek(0)

with Image.open(buffer) as image:
    image.load()

    size = image.size

    sampling = JpegImagePlugin.get_sampling(
        image
    )

    print(
        "JPEG test dimensions:",
        size,
    )

    print(
        "JPEG sampling value:",
        sampling,
    )

    if size != (192, 128):
        raise RuntimeError(
            f"JPEG dimension verification failed: {size}"
        )

    if sampling != 0:
        raise RuntimeError(
            f"JPEG 4:4:4 verification failed. "
            f"Sampling value: {sampling}"
        )

print("JPEG 4:4:4 encoder verification passed.")
PY

# ==========================================================
# VALIDATION 6 — Application imports and dimension calculation
# ==========================================================

RUN python - <<'PY'
import sys
import traceback

print("Importing application enhancement dispatcher...")

try:
    from core.detail_engine import DetailEngine

except Exception:
    print(
        "APPLICATION IMPORT FAILED: core.detail_engine",
        file=sys.stderr,
    )

    traceback.print_exc()

    sys.exit(1)

cases = [
    (
        1207,
        1527,
        (3035, 3840),
    ),
    (
        1527,
        1207,
        (3840, 3035),
    ),
]

for width, height, expected in cases:
    actual = DetailEngine._dimensions(
        width,
        height,
        "4k",
    )

    print(
        f"Input: {width}x{height} "
        f"Expected: {expected} "
        f"Actual: {actual}"
    )

    if actual != expected:
        raise RuntimeError(
            f"4K dimension error: "
            f"input={width}x{height}, "
            f"expected={expected}, actual={actual}"
        )

print("Application 4K dimension verification passed.")
PY

# ==========================================================
# VALIDATION 7 — Actual application JPEG encoder
# ==========================================================

RUN python - <<'PY'
import os
import sys
import tempfile
import traceback

import numpy as np

from PIL import Image, JpegImagePlugin

print("Importing application JPEG encoder...")

try:
    from core.super_resolution import save_jpeg

except Exception:
    print(
        "APPLICATION IMPORT FAILED: "
        "core.super_resolution.save_jpeg",
        file=sys.stderr,
    )

    traceback.print_exc()

    sys.exit(1)

test = np.zeros(
    (128, 192, 3),
    dtype=np.uint8,
)

test[:, :, 0] = 25
test[:, :, 1] = 90
test[:, :, 2] = 160

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(
        directory,
        "jpeg_sampling_check.jpg",
    )

    try:
        quality, size = save_jpeg(
            test,
            path,
        )

    except Exception:
        print(
            "APPLICATION JPEG ENCODER FAILED",
            file=sys.stderr,
        )

        traceback.print_exc()

        sys.exit(1)

    if not os.path.isfile(path):
        raise RuntimeError(
            "Application JPEG encoder created no file."
        )

    if quality < 95:
        raise RuntimeError(
            f"Application JPEG quality is only {quality}. "
            "Expected at least 95."
        )

    with Image.open(path) as image:
        image.load()

        actual_size = image.size

        sampling = JpegImagePlugin.get_sampling(
            image
        )

        print(
            "Application JPEG dimensions:",
            actual_size,
        )

        print(
            "Application JPEG quality:",
            quality,
        )

        print(
            "Application JPEG sampling:",
            sampling,
        )

        print(
            "Application JPEG bytes:",
            size,
        )

        if actual_size != (192, 128):
            raise RuntimeError(
                f"Unexpected JPEG dimensions: "
                f"{actual_size}"
            )

        if sampling != 0:
            raise RuntimeError(
                f"Application JPEG sampling is {sampling}; "
                "expected 0 for 4:4:4."
            )

print("Application JPEG encoder verified successfully.")
PY

# ==========================================================
# Production permissions
# ==========================================================

RUN useradd \
        --create-home \
        --uid 1000 \
        appuser \
    && mkdir -p \
        /app/models \
        /tmp/imageenhancer \
    && chown -R appuser:appuser \
        /app/models \
        /tmp/imageenhancer \
    && chmod -R a+rX \
        /app/sr_weights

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
