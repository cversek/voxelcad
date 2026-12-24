# VoxelCAD Build Makefile — run from repo root
#
# Usage:
#   make              # pip install and build Cython extensions
#   make build        # Just compile Cython extensions
#   make test         # Run test suite
#   make benchmark    # Time rendering, booleans and export
#   make docs-images  # Regenerate documentation images
#   make help         # Show all targets
#
# All targets work on the branch that is checked out, as it is.

PYTHON ?= python
SIZE ?= small

.PHONY: all pull install build help test benchmark docs-images clean

all: install build  ## Install, and build extensions

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

pull:  ## Pull the branch that is checked out
	git pull --ff-only

install:  ## Editable install with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

build:  ## Compile Cython extensions (OpenMP parallel kernels)
	$(PYTHON) setup.py build_ext --inplace
	@echo "--- Build complete: $$(git log --oneline -1) ---"

test:  ## Run test suite
	$(PYTHON) -m pytest tests/ -v

benchmark:  ## Run benchmarks (SIZE=small, medium or large)
	$(PYTHON) benchmarks/run_benchmarks.py --size $(SIZE)

docs-images:  ## Regenerate documentation example images
	$(PYTHON) docs/tools/extract_examples.py
	$(PYTHON) docs/tools/render_examples.py

clean:  ## Remove build artifacts and compiled extensions
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	find src -name '*.so' -delete
	find src -name '*.c' -path '*/_kernels/*' -delete
	find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
