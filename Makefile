# Top-level developer entrypoint for zerollama.
# Note: vendor llama.cpp patch/sync workflows remain in Makefile.sync (`make -f Makefile.sync ...`).

.DEFAULT_GOAL := help

GO ?= go
GO_TEST_FLAGS ?= -mod=readonly -count=1

# Exact core Go packages tested by .github/workflows/zerollama-regression.yaml (go-server job).
GO_CORE_PKGS := \
	./server/... \
	./envconfig/... \
	./llm/... \
	./openai/... \
	./anthropic/... \
	./middleware/... \
	./discover/... \
	./cmd/... \
	./fleet/... \
	./decision/... \
	./describe/... \
	./x/trainingworker/... \
	./x/runtimeworker/... \
	./x/trainprio/...

# Fast pure-Go subset (no CGO / C++ toolchain required).
GO_FAST_PKGS := \
	./envconfig/... \
	./anthropic/... \
	./agentstats/... \
	./api/... \
	./server/openapi/... \
	./server/remotestore/... \
	./server/sleepsteer/... \
	./server/modality/loopbackproc/... \
	./server/modality/whispercli/... \
	./server/modality/qwen3asr/... \
	./server/modality/kokoro/... \
	./server/modality/neuralvad/...

.PHONY: help ensure-headers check check-pin check-patches audit-patches \
	test test-go test-go-fast test-runtime test-training \
	build-mac build-cuda build-edge doctor

##@ General

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make <target>\n"} \
		/^##@/ {printf "\n%s\n", substr($$0, 5)} \
		/^[a-zA-Z0-9_.-]+:.*##/ {sub(/^[ \t]+/, "", $$2); printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

ensure-headers: ## Generate/verify CGO ggml/llama version headers
	./scripts/phase/ensure_ggml_version_h.sh

doctor: ## Run zerollama doctor (uses ./zerollama or go run fallback)
	@if [ -x ./zerollama ]; then \
		./zerollama doctor; \
	else \
		$(GO) run -mod=readonly . doctor; \
	fi

##@ Checks & Audits

check: ## Run offline checks (pin sync, GPU scripts, patch doctor & audit)
	./scripts/check_pin_sync.sh
	./scripts/check_gpu_scripts.sh
	./scripts/vendor/llama_patch_doctor.sh
	./scripts/vendor/audit_llama_patches.py --fail-on-duplicates --json >/dev/null

check-pin: ## Verify llama.cpp pin consistency across repo files
	./scripts/check_pin_sync.sh

check-patches: ## Run llama.cpp patch/vendor doctor
	./scripts/vendor/llama_patch_doctor.sh

audit-patches: ## Audit llama/patches/*.patch topics, hotspots, and duplicates
	./scripts/vendor/audit_llama_patches.py

##@ Tests

test: check test-go-fast ## Run offline checks and fast pure-Go unit tests

test-go: ensure-headers ## Run core Go test suite with CGO (mirrors CI)
	CGO_ENABLED=1 OLLAMA_NO_CLOUD=true $(GO) test $(GO_TEST_FLAGS) $(GO_CORE_PKGS)

test-go-fast: ## Run pure-Go (CGO_ENABLED=0) unit test subset
	CGO_ENABLED=0 OLLAMA_NO_CLOUD=true $(GO) test $(GO_TEST_FLAGS) $(GO_FAST_PKGS)

test-runtime: ## Run Python runtime pytest suite (runtime/)
	@cd runtime && \
	if [ -x .venv/bin/python ]; then \
		PYTHONPATH=. .venv/bin/python -m pytest tests/ -q --ignore=tests/test_supervisor.py; \
	elif command -v uv >/dev/null 2>&1; then \
		PYTHONPATH=. uv run python -m pytest tests/ -q --ignore=tests/test_supervisor.py; \
	else \
		PYTHONPATH=. python3 -m pytest tests/ -q --ignore=tests/test_supervisor.py; \
	fi

test-training: ## Run Python training unit tests (tests/test_training_*.py)
	@if [ -x .venv-training/bin/python ]; then \
		.venv-training/bin/python -m unittest discover -s tests -p 'test_training_*.py' -v; \
	else \
		python3 -m unittest discover -s tests -p 'test_training_*.py' -v; \
	fi

##@ Builds

build-mac: ## Build zerollama on macOS (CGO + Metal)
	./scripts/build/build_zerollama_mac.sh

build-cuda: ## Build zerollama on Linux with CUDA
	./scripts/build_zerollama_cuda.sh

build-edge: ## Build zerollama edge target
	./scripts/build/build_zerollama_edge.sh
