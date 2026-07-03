FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the package first (deps + editable install). src/ is copied before the
# install so the editable target resolves; compose bind-mounts overlay it in dev.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e .

COPY config ./config
COPY app ./app

# Run as non-root.
RUN useradd -m bench && mkdir -p /app/results && chown -R bench /app
USER bench

EXPOSE 8501

# Default: the interactive playground. One-off benchmarks use `docker compose run`.
CMD ["streamlit", "run", "app/chat.py", "--server.address=0.0.0.0", "--server.port=8501"]
