# syntax=docker/dockerfile:1.7

# ---- Build stage: resolve deps and (optionally) preload models ----
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

# System deps for python-magic (libmagic), PyMuPDF, and `pip install` from a
# git remote (needed for transformers @ huggingface main, see below).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        libmagic1 \
        && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.6 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

# LETHE_BUILD_MODELS values:
#   false        — minimal install, no ML models baked (default, CI)
#   spacy-only   — install Presidio + spaCy fr_core_news_lg (~545 MB). Privacy
#                  filter stays disabled at runtime (LETHE_ENABLE_PRIVACY_FILTER=false).
#                  This is the production default until a GH Actions runner with
#                  more disk space lets us bake openai/privacy-filter too.
#   true         — also bake openai/privacy-filter (~1.5 GB MoE). Currently
#                  blows the ubuntu-latest runner's available disk during build.
ARG LETHE_BUILD_MODELS=false
ENV TRANSFORMERS_CACHE=/opt/models/transformers \
    HF_HOME=/opt/models/hf

# Always create the model cache directory so the runtime stage can `COPY` from
# it unconditionally, even when LETHE_BUILD_MODELS doesn't actually populate it.
RUN mkdir -p /opt/models

RUN case "$LETHE_BUILD_MODELS" in \
        true) \
            uv sync --no-dev --extra presidio --extra privacy-filter && \
            # openai/privacy-filter ships a TokenizersBackend tokenizer that \
            # the latest PyPI release of transformers (4.57) doesn't know yet \
            # — pull the main branch which carries the support. \
            uv pip install --upgrade "transformers @ git+https://github.com/huggingface/transformers.git" && \
            uv run python -m spacy download fr_core_news_lg && \
            uv run python -c "from transformers import AutoTokenizer, AutoModelForTokenClassification; \
                AutoTokenizer.from_pretrained('openai/privacy-filter'); \
                AutoModelForTokenClassification.from_pretrained('openai/privacy-filter')" \
            ;; \
        spacy-only) \
            uv sync --no-dev --extra presidio && \
            uv run python -m spacy download fr_core_news_lg \
            ;; \
        *) \
            uv sync --no-dev \
            ;; \
    esac

# ---- Runtime stage ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    TRANSFORMERS_CACHE=/opt/models/transformers \
    HF_HOME=/opt/models/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        libmagic1 \
        && rm -rf /var/lib/apt/lists/* \
    && addgroup --system lethe && adduser --system --ingroup lethe --uid 1001 lethe

WORKDIR /app
COPY --from=builder --chown=lethe:lethe /app /app
COPY --from=builder --chown=lethe:lethe /opt/models /opt/models

USER lethe:lethe
EXPOSE 8000

# readOnlyRootFilesystem is enforced at the Kubernetes manifest level (Lot 7).
# emptyDir.medium=Memory must back any writable mount the container needs.
ENTRYPOINT ["uvicorn", "lethe_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
