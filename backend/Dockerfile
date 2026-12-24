FROM python:3.12-slim

WORKDIR /app

ENV HERMES_MODEL=deepseek-v4.1-flash \
    HERMES_BASE_URL=https://api-ai.mai.ru/v1 \
    HERMES_REASONING_EFFORT=low

COPY pyproject.toml .
RUN pip install --no-cache-dir "setuptools>=75" wheel
# Install Backend and the Hermes adapter together so pip checks their shared dependencies.
RUN pip install --no-cache-dir --no-build-isolation ".[hermes]" && pip check

# The multilingual output pass uses a pinned offline model. The model is
# downloaded during image build and is never sent to an external translator at
# request time; the downloader verifies SHA-256 before accepting each file.
COPY scripts ./scripts
RUN python scripts/fetch_guard_translation.py /app/guard-models

# Hermes has a different Linux identity and writable workspace from Backend.
RUN command -v setpriv >/dev/null \
    && groupadd --gid 20001 mai_hermes \
    && useradd --uid 20001 --gid mai_hermes --no-log-init --create-home --shell /bin/sh mai_hermes \
    && install -d -m 0700 -o mai_hermes -g mai_hermes /workspace /home/mai_hermes/.hermes
COPY --chown=mai_hermes:mai_hermes hermes-profile /home/mai_hermes/.hermes

COPY app ./app
COPY alembic ./alembic
COPY fixtures ./fixtures
COPY alembic.ini .
COPY start_backend.sh .

EXPOSE 8000

CMD ["sh", "/app/start_backend.sh"]
