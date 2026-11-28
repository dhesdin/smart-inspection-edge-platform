# image
FROM python:3.12-slim
# set working directory
WORKDIR /app
# copy the uv binary from its official image
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/
# copy dependency files first (layer cache)
COPY pyproject.toml uv.lock ./
# install dependencies
RUN uv sync --locked --no-install-project --no-dev --extra train --extra cpu --extra serve 
# copy source code and other necessary files to the container
COPY src/ ./src/
COPY configs/ ./configs/
# install the project itself (dependencies are already in place)
RUN uv sync --locked --no-dev --extra train --extra cpu --extra serve

# pretrained backbone weights are downloaded at build time, not at every container start
ENV TORCH_HOME=/app/.cache/torch
RUN .venv/bin/python -c "from smart_inspection.config.loader import resolve_config_paths; from smart_inspection.models.weights import resolve_backbone_weights; p = resolve_config_paths(config_path='common.yaml')['params']; resolve_backbone_weights(backbone=p['backbone'], backbone_weights=p['backbone_weights']).get_state_dict(progress=False)"

RUN useradd --create-home appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "--host", "0.0.0.0", "--port", "8000", "smart_inspection.api.app:app"]

