# syntax=docker/dockerfile:1.7

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

# System runtime libraries required by OpenCV & Ultralytics (no build-essential needed for prebuilt wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 1. Install dependencies BEFORE copying application code for optimal Docker layer caching
COPY requirements.txt /app/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install -r /app/requirements.txt

# 2. Create non-root runtime user
RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --no-create-home appuser && \
    mkdir -p /app/weights /app/debug_captures /tmp/Ultralytics /tmp/matplotlib && \
    chown -R appuser:appgroup /app /tmp/Ultralytics /tmp/matplotlib

# 3. Copy only production model weights and application code
COPY --chown=appuser:appgroup weights/yolov8_vietfood_seg.pt /app/weights/yolov8_vietfood_seg.pt
COPY --chown=appuser:appgroup app /app/app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
