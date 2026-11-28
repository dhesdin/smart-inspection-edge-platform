# Dashboard image: pure HTTP client of the API, installed with the "dashboard" extra only (no torch).
FROM python:3.12-slim
# set working directory
WORKDIR /app
# copy the uv binary from its official image
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/
# copy dependency files first (layer cache)
COPY pyproject.toml uv.lock ./
# install dependencies
RUN uv sync --locked --no-install-project --no-dev --extra dashboard
# copy source code (the dashboard reads no configs/ file)
COPY src/ ./src/
# install the project itself (dependencies are already in place)
RUN uv sync --locked --no-dev --extra dashboard

RUN useradd --create-home appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501
CMD ["streamlit", "run", "src/smart_inspection/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
