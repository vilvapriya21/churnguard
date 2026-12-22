# syntax=docker/dockerfile:1
#
# ChurnGuard prediction API.
#
# Two stages keep the final image small:
#   builder  installs the libraries with uv (build tools and caches stay here)
#   runtime  copies only the ready virtual environment and the source code
#
# Build:  docker build -t churnguard-api .
# Run:    docker run -p 8000:8000 \
#           -e CHURNGUARD_MLFLOW__TRACKING_URI=http://host.docker.internal:5000 \
#           churnguard-api
#
# No settings or secrets are baked in: the MLflow address (and any
# MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD) are passed with -e
# when the container starts.

ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_VERSION=0.13.8

# --------------------------------------------------------------------------- #
# uv binary, taken from its official image (pinned, same version as CI)
# --------------------------------------------------------------------------- #
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --------------------------------------------------------------------------- #
# Stage 1: builder
# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /bin/uv

# UV_COMPILE_BYTECODE: precompile .pyc files so the container starts faster.
# UV_LINK_MODE=copy:   real files, not links into the cache (the cache is
#                      only mounted during the build).
# UV_PYTHON_DOWNLOADS: use the image's Python, never download another one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Layer caching: dependency files change rarely, code changes often. Copying
# and installing them first means a code-only change reuses this layer and
# skips the slow install.
COPY pyproject.toml uv.lock ./

# --frozen:              install exactly what uv.lock says, never re-resolve
# --no-default-groups:   runtime libraries only (no dev or pipeline tools)
# --no-install-project:  only the libraries; the code is added in stage 2
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# Image size: libraries ship their own test suites (about 100 MB for numpy,
# scipy, pandas and scikit-learn) that a running API never imports. Deleting
# them here, in the builder, means they never reach the final image. Compiled
# .pyc files for them go with the folders.
RUN find /app/.venv -type d \( -name tests -o -name test \) -prune -exec rm -rf {} + \
    && find /app/.venv -type f \( -name "*.pyi" -o -name "*.pxd" -o -name "*.h" \) -delete

# --------------------------------------------------------------------------- #
# Stage 2: runtime
# --------------------------------------------------------------------------- #
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="churnguard-api" \
      org.opencontainers.image.description="Customer churn prediction API"

# PYTHONPATH:    the code is used from /app/src, so config.py finds
#                /app/configs next to it.
# APP_ENV=prod:  load configs/prod.yaml unless told otherwise.
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=prod

# A dedicated user with a fixed ID. Running as root inside a container means
# a security hole in the app would get root rights over the container.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home app

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY src ./src

USER 10001

EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering 200.
# start-period gives the model time to download at startup.
# Uses Python's standard library, so no curl is needed in the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]

CMD ["uvicorn", "churnguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
