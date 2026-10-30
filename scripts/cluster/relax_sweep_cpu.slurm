#!/bin/bash
# CPU node: is batching ever slower than serial on the CPU? turbomace.relax batched vs serial against
# structure size (MgO supercells, MACE-OMAT-0 medium), then a mixed-size queue with the cost-model
# "auto" against fixed serial thresholds. fp64 and fp32.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/relax_sweep_cpu.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
#SBATCH --job-name=tm-relax-sweep-cpu
#SBATCH --qos=bbdefault
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=build/jobs/relax-sweep-cpu-%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
# CPU node: a CUDA build of the extension needs libcuda.so.1 at import; set CUDA_STUB_DIR to a directory
# holding it (a symlink to $EBROOTCUDA/lib64/stubs/libcuda.so)
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}${CUDA_STUB_DIR:+:$CUDA_STUB_DIR}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PYTHONUTF8=1 LANG=C.UTF-8
echo "host $(hostname) commit $(git rev-parse --short HEAD) cpus ${SLURM_CPUS_PER_TASK:-16}"
lscpu | grep "Model name"
MODEL=${TM_BENCH_MODEL:-$PWD/build/models/mace-omat-0-medium.model}

for prec in fp32 fp64; do
    echo "=== batched vs serial against size, $prec"
    python -u -m bench.sweep_relax --model "$MODEL" --device cpu --precision "$prec" --tools turbomace \
        --refill auto --batching batched,serial --sizes 8,64,216,512 --total-atoms 2048 --steps 300 \
        --output "bench/results/relax-sweep-cpu-size-$prec-${SLURM_JOB_ID:-local}.json"
    echo "=== mixed sizes in one queue, $prec"
    python -u -m bench.sweep_relax --model "$MODEL" --device cpu --precision "$prec" --tools turbomace --mixed \
        --refill auto --batching auto,auto@1024,auto@216,serial --sizes 8,64,216,512,1000 --total-atoms 1024 \
        --steps 300 --output "bench/results/relax-sweep-cpu-mixed-$prec-${SLURM_JOB_ID:-local}.json"
done
