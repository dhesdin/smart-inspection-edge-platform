.PHONY: help setup test lint format clean api dashboard

UV := $(shell command -v uv 2>/dev/null)

# Workstation = every extra + the CUDA 13.2 PyTorch build. Override for a smaller target,
# e.g. `make setup EXTRAS=serve,edge` or `make setup EXTRAS=train,cpu,dev` (no NVIDIA GPU).
EXTRAS ?= train,cu132,export,serve,dashboard,edge,dev
comma := ,
EXTRA_FLAGS := $(foreach extra,$(subst $(comma), ,$(EXTRAS)),--extra $(extra))

# Inspection API bind address, e.g. `make api API_HOST=0.0.0.0` to expose it on the network.
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

# Dashboard: API it calls, e.g. `make dashboard SIP_API_URL=http://192.168.1.10:8000`. Streamlit listens on localhost only.
SIP_API_URL ?= http://127.0.0.1:8000

help:
	@echo "Makefile commands:"
	@echo "  setup 	- Set up the virtual environment and install dependencies (EXTRAS=$(EXTRAS))"
	@echo "  test	-  Run unitary tests"
	@echo "  lint 	- Run ruff check and format"
	@echo "  clean 	- Remove Python and tool caches (__pycache__, .pytest_cache, .ruff_cache); outputs/ is never touched"
	@echo "  api 	- Start the inspection API with uvicorn ($(API_HOST):$(API_PORT))"
	@echo "  dashboard - Start the Streamlit dashboard on 127.0.0.1:8501 (SIP_API_URL=$(SIP_API_URL))"

setup:
ifeq ($(strip $(UV)),)
	$(error "uv is required: https://docs.astral.sh/uv/getting-started/installation/")
endif
	@echo "Syncing .venv with uv.lock (extras: $(EXTRAS))..."
	uv sync --locked $(EXTRA_FLAGS)
	@echo "Setup complete. Activate the venv with: source .venv/bin/activate"

test: 
	@echo "Running unit tests..."
	.venv/bin/python -m pytest tests/ -q

lint:
	@echo "Runnin lint tests..."
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format: 
	@echo "Running code formatting..."
	.venv/bin/ruff check --fix . && .venv/bin/ruff format .

clean:
	@echo "Removing caches..."
	find . -type d -name "__pycache__" -exec rm -rf {} + && \
	rm -rf .pytest_cache .ruff_cache

api:
	@echo "Starting the inspection API on $(API_HOST):$(API_PORT)..."
	.venv/bin/uvicorn smart_inspection.api.app:app --host $(API_HOST) --port $(API_PORT)

dashboard:
	@echo "Starting the dashboard on 127.0.0.1:8501 (API: $(SIP_API_URL))..."
	SIP_API_URL=$(SIP_API_URL) .venv/bin/streamlit run src/smart_inspection/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
