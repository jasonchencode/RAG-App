FROM python:3.13-slim

# Copy pinned uv binary for fast, reproducible lockfile installs
COPY --from=ghcr.io/astral-sh/uv:0.9.16 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install production dependencies first for optimal Docker layer caching (excludes eval group)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-group eval

# Copy only runtime application modules
COPY custom_types.py data_loader.py vector_db.py rag_pipeline.py main.py streamlit_app.py ./

# Create non-root user and shared uploads mount point
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/uploads \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
