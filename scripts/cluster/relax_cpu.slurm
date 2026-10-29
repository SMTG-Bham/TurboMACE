#!/bin/bash
# CPU test suite (including tests/test_relax.py) on an Ice Lake node, with the shared PhaseFinder env.
#   sbatch scripts/cluster/relax_cpu.slurm
#SBATCH --job-name=tm-relax-cpu
#SBATCH --account=scanlodo-jm-green-h2
#SBATCH --qos=bbdefault
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=build/jobs/relax-cpu-%j.out
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${PHASEFINDER_ENV:-/rds/projects/s/scanlodo-jm-green-h2/conda/conda_envs/phasefinder}
# CPU node: the CUDA build of the extension needs libcuda.so.1 at import, so use the driver stub
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}:${CUDA_STUB_DIR:-/rds/projects/s/scanlodo-jm-green-h2/turbomace/.cudastub}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "host $(hostname) commit $(git rev-parse --short HEAD)"
python -m pytest -q -W ignore tests/ -m "not cuda and not slow" -p no:cacheprovider
