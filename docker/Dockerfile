# syntax=docker/dockerfile:1.7
#
# The embedding job as an image: the package, its scripts and configs, the locked Python
# environment and the weights of the selected encoder. No dataset is in it. Images are
# read from, and stores written to, directories mounted at run time.
#
# Build from the repository root, so that the lock file is in the build context:
#   uv run poe docker-build

# Both base images are pinned by digest: a tag can be moved to other content, a digest
# cannot. Python 3.12 as in pyproject.toml; uv in the version the lock was written with.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.10.2@sha256:94a23af2d50e97b87b522d3cea24aaf8a1faedec1344c952767434f69585cbf9

FROM ${UV_IMAGE} AS uv

# --- environment: installed from the lock and nothing else ---------------------------------
FROM ${PYTHON_IMAGE} AS environment
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_PROGRESS=1
WORKDIR /app
# Only the dependencies, without the project: this stage is rebuilt when the lock changes
# and not on an edit of the code, and it is by far the largest part of the image. --locked
# fails if the lock does not fit pyproject.toml; --no-dev leaves out the tools of
# development.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# --- weights: fetched once at build time, so that a run needs no network -----------------
FROM environment AS weights
ENV HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1
# Builds the selected encoder of configs/embed.yaml on the CPU with the code of the
# package, which downloads exactly the files a run will ask for and makes the checks a
# run makes.
RUN --mount=type=bind,source=src,target=/app/src \
    --mount=type=bind,source=scripts/fetch_weights.py,target=/app/scripts/fetch_weights.py \
    --mount=type=bind,source=configs/embed.yaml,target=/app/configs/embed.yaml \
    /app/.venv/bin/python scripts/fetch_weights.py --encoder configs/embed.yaml

# --- pipeline: what runs ------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS pipeline
# A fixed, unprivileged user. Mounted directories usually belong to someone else, so
# everything the image itself owns is readable by all and a run may pass its own --user.
RUN groupadd --gid 10001 dsm \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin dsm
WORKDIR /app
# Largest and most stable first, so that a new version of the code adds a small layer on
# top of layers a machine already holds.
COPY --from=environment /app/.venv /app/.venv
COPY --from=weights /opt/hf /opt/hf
COPY pyproject.toml uv.lock data_sources.json ./
COPY splits/manifest.json ./splits/manifest.json
COPY configs ./configs
COPY scripts ./scripts
COPY src ./src
RUN mkdir -p /app/data /app/artifacts /app/mlruns && chmod 0777 /app/mlruns
# The commit the image was built from, and whether the tree had uncommitted changes: the
# run records of the package read these where there is no repository to ask.
ARG GIT_COMMIT=""
ARG GIT_DIRTY=""
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DSM_GIT_COMMIT=${GIT_COMMIT} \
    DSM_GIT_DIRTY=${GIT_DIRTY}
LABEL org.opencontainers.image.title="dsm embedding job" \
      org.opencontainers.image.description="Batch image embedding with a locked environment and baked-in encoder weights" \
      org.opencontainers.image.revision=${GIT_COMMIT}
USER 10001:10001
ENTRYPOINT ["python"]
CMD ["scripts/embed_images.py", "--help"]

# --- environment of the measurement: the second lock ----------------------------------------
FROM ${PYTHON_IMAGE} AS accel-environment
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_PROGRESS=1
WORKDIR /app
# The second environment names the project as a dependency by path. The project is left
# out here and put on the import path in the final stage, like in the pipeline image.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=envs/accel/pyproject.toml,target=envs/accel/pyproject.toml \
    --mount=type=bind,source=envs/accel/uv.lock,target=envs/accel/uv.lock \
    UV_PROJECT_ENVIRONMENT=/app/envs/accel/.venv \
    uv sync --project envs/accel --locked --no-dev --no-install-package dsm

# --- bench: the throughput measurement, with the other runtimes ----------------------------
FROM ${PYTHON_IMAGE} AS bench
# torch.compile builds part of what it generates with a C++ compiler at run time.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 dsm \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin dsm
WORKDIR /app
COPY --from=accel-environment /app/envs/accel/.venv /app/envs/accel/.venv
COPY --from=weights /opt/hf /opt/hf
COPY pyproject.toml uv.lock data_sources.json ./
COPY envs/accel/pyproject.toml envs/accel/uv.lock ./envs/accel/
COPY splits/manifest.json ./splits/manifest.json
COPY configs ./configs
COPY scripts ./scripts
COPY src ./src
RUN mkdir -p /app/data /app/artifacts /app/mlruns && chmod 0777 /app/mlruns
ARG GIT_COMMIT=""
ARG GIT_DIRTY=""
# Every run of the measurement, of either kind, starts with the interpreter of the second
# environment, named directly: the image was built from its lock and has no network.
ENV PATH=/app/envs/accel/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DSM_ACCEL_PYTHON=/app/envs/accel/.venv/bin/python \
    DSM_GIT_COMMIT=${GIT_COMMIT} \
    DSM_GIT_DIRTY=${GIT_DIRTY}
LABEL org.opencontainers.image.title="dsm throughput measurement" \
      org.opencontainers.image.description="The embedding step under PyTorch, ONNX Runtime and TensorRT, from the second locked environment" \
      org.opencontainers.image.revision=${GIT_COMMIT}
USER 10001:10001
ENTRYPOINT ["python"]
CMD ["scripts/bench_throughput.py", "--help"]
