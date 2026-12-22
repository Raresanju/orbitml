# --- frontend build -----------------------------------------------------------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- runtime ------------------------------------------------------------------
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# Dependencies first, so code changes do not reinstall them. torch (the optional
# "deep" extra) is only needed to train the GRU and is left out of the image.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY orbitml ./orbitml
RUN uv sync --frozen --no-dev
COPY --from=web /web/dist /app/static

RUN useradd --create-home --uid 1000 orbitml && mkdir /data && chown orbitml /data
USER orbitml
ENV PATH="/app/.venv/bin:$PATH" \
    ORBITML_DATA_DIR=/data \
    ORBITML_STATIC_DIR=/app/static \
    ORBITML_CORS_ORIGINS=http://localhost:8000
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["orbitml", "serve", "--host", "0.0.0.0", "--port", "8000"]
