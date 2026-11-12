#!/bin/bash
set -euo pipefail
baseline=/work/e05/e05/ogs353/turbomace-hip-20261111/baseline-feature-v3
cd "$baseline"
export PYTHONPATH="$baseline/build/disable_editable:$baseline/python:$baseline:$baseline/tests:${PYTHONPATH-}"
exec "$@"
