# syntax=docker/dockerfile:1.7
# Imagen de Cloud Run para cv-agent. Ver docs/ARQUITECTURA.md (ADR-023).
#
# Requisitos que se cumplen aquí (y en el despliegue de T21):
#  - Usuario no-root (uid 10001), multi-stage, sin herramientas de build en la etapa final.
#  - `index/` se construye en CI (scripts/build_index.py) ANTES de `docker build`; viaja en la imagen.
#  - Sin .env en la imagen: toda la configuración llega por variables de entorno (Secret Manager).
#  - Logs: JSON de la app (JsonFormatter); uvicorn sin access log en texto plano.
#  - T21 (flags de `gcloud run deploy`, no de la imagen): --no-cpu-throttling, --cpu-boost,
#    GCP_PROJECT, OTEL_EXPORTER=gcp.

# ---------- Etapa 1: dependencias ----------
FROM python:3.15-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system
# Solo el lockfile: esta capa se reutiliza mientras no cambien las dependencias.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# ---------- Etapa 2: runtime ----------
FROM python:3.15-slim
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY app ./app
COPY knowledge ./knowledge
COPY index ./index
# Bytecode del código propio (como root; el usuario final no puede escribir en /app) y sin pip
# en la imagen final (el venv no lo necesita; no se instala nada en runtime).
RUN python -m compileall -q app     && rm -rf /usr/local/bin/pip* /usr/local/lib/python3.12/site-packages/pip*
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080
USER 10001
EXPOSE 8080
# --factory: `create_app` lee la configuración del entorno al arrancar y falla claro si falta algo.
# --no-proxy-headers: defensivo. `security.deps.client_ip` lee la ÚLTIMA entrada de X-Forwarded-For
#   (Cloud Run agrega la IP real al final). El valor por defecto de uvicorn solo confía en 127.0.0.1,
#   así que de todos modos no reescribiría request.client desde el peer de Cloud Run; el flag lo deja
#   explícito. Efecto lateral: X-Forwarded-Proto se ignora (la app no construye URLs absolutas).
# --timeout-graceful-shutdown 8: Cloud Run da ~10 s tras SIGTERM; `sh -c exec` deja a uvicorn como
#   PID 1 para que reciba la señal.
# --no-access-log + --log-config: sin líneas de acceso en texto plano; los logs de uvicorn salen por
#   el handler JSON de la app. Un solo worker: rate limit y estado en memoria son por instancia.
CMD ["sh", "-c", "exec uvicorn --factory app.main:create_app --host 0.0.0.0 --port ${PORT} --no-proxy-headers --no-access-log --no-server-header --timeout-graceful-shutdown 8 --log-config app/uvicorn_log.json"]
