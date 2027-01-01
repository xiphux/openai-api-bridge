# syntax=docker/dockerfile:1.29@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
#
# Multi-stage build using uv. Builder installs deps + the package into a
# venv; runtime copies the venv into a fresh image. Both stages run on
# python's alpine image for a ~100MB savings over its slim one — every
# native dep in this project (pydantic_core, uvloop, httptools,
# watchfiles) ships a musllinux wheel, so `uv sync` pulls pre-built
# wheels and never has to compile from source.

FROM python:3.15-alpine@sha256:13776e2caf0d34b5e76aedb7cec8682d4912b694e2cfda15ec7391124c1d211b AS builder

# uv ships as a statically-linked musl binary in the scratch image, so
# the same artifact runs on alpine just as it would on glibc — no need
# to switch to an alpine-tagged uv image. From Docker Hub rather than
# ghcr.io, which gives Renovate no release dates, and without one it never
# proposes an update that has to wait out a cooldown.
COPY --from=astral/uv:0.11@sha256:77280f2f771df71f90786c314fe1bbc1e023feac652969bbf139c280babf2eb7 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# 1) Install dependencies first (without the project) for better layer caching.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# 2) Copy the rest of the source and install the project itself.
# LICENSE must be in the build context for `uv sync` to honor the
# `license-files = ["LICENSE"]` declaration in pyproject.toml.
COPY src /app/src
COPY pyproject.toml uv.lock README.md LICENSE /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


FROM python:3.15-alpine@sha256:13776e2caf0d34b5e76aedb7cec8682d4912b694e2cfda15ec7391124c1d211b AS runtime

# sqlite CLI for ad-hoc inspection of the state.db (file metadata, job
# tracking, eviction queue). ~1.5 MB and doesn't run unless invoked —
# avoids needing to docker cp the file out to look at it.
#
# `apk upgrade` first: the base image is only rebuilt now and then, so it
# routinely ships packages Alpine has already patched. A cached layer would
# hold an older upgrade until the base changes, so docker.yml builds this
# stage with `no-cache-filters: runtime`; a local build with a warm cache
# needs `--no-cache-filter runtime` for the same.
RUN apk upgrade --no-cache \
 && apk add --no-cache sqlite

# Run as a non-root user. Image-time UID/GID; the actual data volume
# should be owned by this UID on the host, OR overridden via --user.
# Alpine's BusyBox provides addgroup/adduser (not the util-linux
# groupadd/useradd we'd use on debian); flag names differ.
RUN addgroup -S -g 10001 bridge \
 && adduser  -S -u 10001 -G bridge -H -D bridge

COPY --from=builder --chown=bridge:bridge /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    BRIDGE_HOST=0.0.0.0 \
    BRIDGE_PORT=8080 \
    BRIDGE_CONFIG_PATH=/etc/openai-api-bridge/config.toml \
    FILES_DIR=/var/lib/openai-api-bridge/files \
    SQLITE_PATH=/var/lib/openai-api-bridge/state.db

# Pre-create runtime data dir so a tmpfs-only deployment still has a
# writable location. Real deployments should mount a persistent volume.
RUN mkdir -p /var/lib/openai-api-bridge \
 && chown -R bridge:bridge /var/lib/openai-api-bridge

# By number, so that Kubernetes can tell it is not root (runAsNonRoot).
USER 10001:10001
WORKDIR /app
EXPOSE 8080

# Built-in healthcheck so docker compose gets it for free (Kubernetes ignores it).
# Uses a raw Python socket — no curl/wget needed in the slim image and no
# API key to leak. Matches the compose-file healthcheck that used to live here.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=5s \
  CMD ["python", "-c", "import os,socket,sys; s=socket.socket(); s.settimeout(2); s.connect(('127.0.0.1',int(os.environ['BRIDGE_PORT']))); s.close(); sys.exit(0)"]

CMD ["openai-api-bridge"]
