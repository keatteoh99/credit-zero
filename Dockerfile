# The scoring API. Run the pipeline first: the image needs models/champion/.
#   docker build -t credit-zero .
#   docker run --rm -p 127.0.0.1:8000:8000 credit-zero

# Stage 1: install only the "api" dependency group, at the versions in uv.lock.
FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --only-group api

# Stage 2: the packages, the code and the champion model, without the build tools.
FROM python:3.11-slim
# LightGBM needs the OpenMP library, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home app
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY src src
COPY models/champion models/champion
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "--factory", "credit_zero.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
