#!/usr/bin/env bash
# Create an isolated, repository-local CPU environment, then install an editable build.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX=${1:-"$ROOT/.conda/dev"}
command -v conda >/dev/null || { echo "Install Miniforge or Conda and put conda on PATH." >&2; exit 1; }
if [[ ! -d "$PREFIX/conda-meta" ]]; then
    if [[ -e "$PREFIX" ]]; then
        echo "Refusing to overwrite a non-Conda path: $PREFIX" >&2
        exit 1
    fi
    conda env create --yes --prefix "$PREFIX" --file "$ROOT/build_tools/environment.yml"
fi
# Avoid downloading the large CUDA runtime into the default CPU environment.
conda run --no-capture-output --prefix "$PREFIX" python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
conda run --no-capture-output --prefix "$PREFIX" python -m pip install -r "$ROOT/build_tools/requirements-dev.txt"
conda run --no-capture-output --prefix "$PREFIX" bash "$ROOT/build_tools/build.sh"
conda run --no-capture-output --prefix "$PREFIX" python -m pip check
conda run --no-capture-output --prefix "$PREFIX" python "$ROOT/build_tools/snapshot.py" --output "$ROOT/build/dev-environment"
printf '\nActivate with: conda activate %q\n' "$PREFIX"
