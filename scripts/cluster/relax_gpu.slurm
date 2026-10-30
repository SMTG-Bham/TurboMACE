#!/bin/bash
# A100: relaxation tests (incl. the real-model comparison with ASE + mace-torch), the GPU adapter and
# neighbour-list tests, then a first turbomace.relax vs torch-sim benchmark.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/relax_gpu.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
# Models as in the rest of TurboMACE: MACE-MP-0 medium for the tests (TM_QUAL_CHECKPOINT) and MACE-OMAT-0
# medium for the benchmark (TM_BENCH_MODEL); both are fetched with mace_mp into build/models if not set.
#SBATCH --job-name=tm-relax-gpu
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=build/jobs/relax-gpu-%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 CMake/3.31.8-GCCcore-13.3.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUTF8=1 LANG=C.UTF-8  # torch._inductor reads its templates with the locale codec
echo "host $(hostname) commit $(git rev-parse --short HEAD)"
nvidia-smi -L

echo "=== incremental rebuild of the editable install (as PhaseFinder/install_turbomace.sh)"
CC=gcc CXX=g++ TURBOMACE_CUDA=ON CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-8} \
    pip install -q --no-build-isolation --no-deps -e "$ROOT" \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90" \
    -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" \
    -Cbuild-dir="$ROOT/build/cuda-phasefinder" || { echo "rebuild failed"; exit 1; }

echo "=== models"
mkdir -p build/models
fetch() {  # fetch <mace_mp name> <file>: save the raw mace-torch model once
    [ -f "$2" ] || python -c "
import sys, torch
from mace.calculators import mace_mp
torch.save(mace_mp(model=sys.argv[1], return_raw_model=True), sys.argv[2])" "$1" "$2" || echo "could not fetch $1"
}
fetch medium build/models/mace-mp-0-medium.model
fetch medium-omat-0 build/models/mace-omat-0-medium.model
export TM_QUAL_CHECKPOINT=${TM_QUAL_CHECKPOINT:-$PWD/build/models/mace-mp-0-medium.model}
MODEL=${TM_BENCH_MODEL:-$PWD/build/models/mace-omat-0-medium.model}
ls -la build/models

echo "=== tests"
python -m pytest -q -W ignore -p no:cacheprovider tests/test_relax.py tests/test_cuda_oom.py tests/test_torchsim.py \
    tests/test_skin_neighbors.py tests/test_cuda_neighbors.py -rs

echo "=== diagnosis of the synthetic-model energy gap"
python -u -W ignore bench/diagnose_relax_gap.py

echo "=== benchmark: turbomace.relax vs torch-sim (strained set, real model)"
for prec in fp64 fp32; do
    python -u -m bench.compare_relax --model "$MODEL" --set strained --count 256 --device gpu \
        --precision "$prec" --optimizers lbfgs,fire,bfgs --cell both \
        --output "bench/results/relax-strained-$prec-${SLURM_JOB_ID:-local}.json"
done
