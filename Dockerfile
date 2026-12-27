# Stage 1: Build React + TypeScript frontend
FROM node:20-alpine AS ui-builder
WORKDIR /build/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python demo-only backend (NO PyTorch / YOLO — fits Render Free 512 MB RAM)
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPORTIQ_DEMO_ONLY=1 \
    SPORTIQ_DATA=/app/data

WORKDIR /app
COPY backend/requirements-demo.txt ./backend/requirements-demo.txt
RUN pip install --no-cache-dir -r ./backend/requirements-demo.txt

COPY backend/ ./backend/
COPY --from=ui-builder /build/frontend/dist ./frontend/dist

# Pinned GitHub Release demo bundle (verified via SHA-256)
ARG DEMO_BUNDLE_URL="https://github.com/rohitughade123-sys/SportIQ-AI-Sports-Analytics/releases/download/v1.0-demo-assets/demo_bundle.tar.gz"
ARG DEMO_BUNDLE_SHA256="d05486028491cac7630dbb1d3cc44a6c0094d969e33d2043ee31cb25ffe812a6"
RUN mkdir -p /app/data && \
    DEMO_BUNDLE_URL="$DEMO_BUNDLE_URL" DEMO_BUNDLE_SHA256="$DEMO_BUNDLE_SHA256" \
    python -c "import hashlib, os, tarfile, urllib.request; \
      url = os.environ['DEMO_BUNDLE_URL']; \
      want = os.environ['DEMO_BUNDLE_SHA256'].strip().lower(); \
      tmp = '/tmp/demo_bundle.tar.gz'; \
      urllib.request.urlretrieve(url, tmp); \
      got = hashlib.sha256(open(tmp, 'rb').read()).hexdigest(); \
      assert got == want, f'SHA256 mismatch: {got} != {want}'; \
      tarfile.open(tmp, 'r:gz').extractall('/app/data'); \
      os.remove(tmp)"

WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001}"]
