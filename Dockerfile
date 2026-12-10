FROM python:3.13.3-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.13 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY nimbusdesk ./nimbusdesk
COPY config ./config
COPY prompts ./prompts
COPY data ./data
COPY tools ./tools
COPY reports ./reports
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8080 8081
CMD ["sh", "-c", "python -m nimbusdesk.bootstrap && exec python -m uvicorn nimbusdesk.api:app --host 0.0.0.0 --port 8080 --workers 1"]
