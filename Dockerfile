FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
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

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

RUN python -m pip install \
    torch==2.10.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY . .

ENV SR_MODEL_DIR=/app/sr_weights

RUN mkdir -p /app/sr_weights \
    && curl -fL \
       --retry 5 \
       --retry-delay 3 \
       --connect-timeout 30 \
       --max-time 300 \
       https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
       -o /app/sr_weights/realesr-general-x4v3.pth \
    && curl -fL \
       --retry 5 \
       --retry-delay 3 \
       --connect-timeout 30 \
       --max-time 300 \
       https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth \
       -o /app/sr_weights/realesr-general-wdn-x4v3.pth

RUN python -c "\
import torch; \
from core.super_resolution import _load_model; \
runtime, model, device = _load_model(0.30); \
test = torch.zeros((1, 3, 16, 16), device=device); \
result = model(test); \
assert tuple(result.shape) == (1, 3, 64, 64); \
print('Neural model validation passed:', tuple(result.shape))"

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /tmp/imageenhancer \
    && mkdir -p /app/models \
    && chown -R appuser:appuser \
       /app/models \
       /tmp/imageenhancer \
    && chmod -R a+rX /app/sr_weights

ENV PORT=8000 \
    TMP_DIR=/tmp \
    WORKERS=1 \
    SR_TILE_SIZE=160 \
    SR_TILE_PADDING=40 \
    SR_CPU_THREADS=2 \
    SR_DETAIL_STRENGTH=0.72 \
    SR_JPEG_QUALITY=93 \
    SR_JPEG_MIN_QUALITY=88 \
    SR_TARGET_MB=4.0 \
    SR_MAX_OUTPUT_PIXELS=50000000 \
    SR_MAX_NATIVE_PIXELS=8000000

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
