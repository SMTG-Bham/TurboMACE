#!/bin/bash
# CPU test suite (including tests/relax/test_relax.py) on an Ice Lake node, in the environment $TM_ENV.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/relax_cpu.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
#SBATCH --job-name=tm-relax-cpu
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
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
# CPU node: a CUDA build of the extension needs libcuda.so.1 at import; set CUDA_STUB_DIR to a directory
# holding it (a symlink to $EBROOTCUDA/lib64/stubs/libcuda.so)
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}${CUDA_STUB_DIR:+:$CUDA_STUB_DIR}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "host $(hostname) commit $(git rev-parse --short HEAD)"
python -m pytest -q -W ignore tests/ -m "not cuda and not slow" -p no:cacheprovider
