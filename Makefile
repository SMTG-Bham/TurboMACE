CONDA ?= conda
ENV_PREFIX ?= $(CURDIR)/.conda/dev
RUN = $(CONDA) run --no-capture-output --prefix "$(ENV_PREFIX)"

.PHONY: help dev build test bench-smoke bench-cpu snapshot
help:
	@echo "dev          Create the local Conda CPU development environment"
	@echo "build        Rebuild the editable native extension"
	@echo "test         Run CPU tests without foundation-model downloads"
	@echo "bench-smoke  Validate the benchmark pipeline"
	@echo "bench-cpu    Run the broader CPU benchmark suite"
	@echo "snapshot     Record exact dependencies in build/dev-environment"

dev:
	bash build_tools/create_env.sh "$(ENV_PREFIX)"

build:
	$(RUN) bash build_tools/build.sh

test:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(RUN) python -m pytest -q -m "not cuda and not slow and not gaudi" tests/

bench-smoke:
	$(RUN) python -m bench.suite run --config bench/configs/smoke.json --output bench/results/smoke.json

bench-cpu:
	$(RUN) python -m bench.suite run --config bench/configs/cpu.json --output bench/results/cpu.json

snapshot:
	$(RUN) python build_tools/snapshot.py --output build/dev-environment
