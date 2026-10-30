#!/bin/bash
# A100: relaxation speed against structure size (bench/sweep_relax.py) for turbomace.relax (refill
# policies x batching modes), torch-sim + TurboMACE, torch-sim + mace-torch and ASE + mace-torch.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/relax_sweep.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
#   STAGES=policy,queue,mixed sbatch --export=ALL scripts/cluster/relax_sweep.slurm   (a subset)
# Stages: tests, policy, queue, mixed, large, tools (default: all).
# Models as in the rest of TurboMACE: MACE-MP-0 medium for the tests (TM_QUAL_CHECKPOINT) and MACE-OMAT-0
# medium for the benchmark (TM_BENCH_MODEL); both are fetched with mace_mp into build/models if not set.
#SBATCH --job-name=tm-relax-sweep
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=build/jobs/relax-sweep-%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUTF8=1 LANG=C.UTF-8  # torch._inductor reads its templates with the locale codec
echo "host $(hostname) commit $(git rev-parse --short HEAD)"
nvidia-smi -L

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
STAGES=",${STAGES:-tests,policy,queue,mixed,large,tools},"
stage() { [[ "$STAGES" == *",$1,"* ]]; }

if stage tests; then
    echo "=== in-flight batching tests (mixed sizes, auto serial routing)"
    python -m pytest -q -W ignore -p no:cacheprovider tests/test_relax.py -k "mixed_sizes or large_structures_alone or refill"
fi

if stage policy; then
    echo "=== refill policy against size, one batch (compaction only; serial was 1.2-85x slower in 59713174)"
    python -u -m bench.sweep_relax --model "$MODEL" --device gpu --precision fp32 --tools turbomace \
        --refill eager,auto,0.5 --batching batched --sizes 8,64,216,512,1000,1728 \
        --output "bench/results/relax-sweep-policy-fp32-${SLURM_JOB_ID:-local}.json"
fi

if stage queue; then
    echo "=== in-flight admission: 4096-atom budget, 32768 atoms per size, so structures queue"
    for prec in fp32 fp64; do
        python -u -m bench.sweep_relax --model "$MODEL" --device gpu --precision "$prec" --tools turbomace \
            --refill eager,auto,0.5 --batching batched --max-atoms 4096 --total-atoms 32768 --max-count 4096 \
            --sizes 8,64,216,512,1000,1728 \
            --output "bench/results/relax-sweep-queue-$prec-${SLURM_JOB_ID:-local}.json"
    done
fi

if stage mixed; then
    echo "=== mixed sizes in one queue: auto (cost model) vs fixed serial thresholds vs serial"
    python -u -m bench.sweep_relax --model "$MODEL" --device gpu --precision fp32 --tools turbomace --mixed \
        --refill auto --batching auto,auto@4096,auto@1000,serial --sizes 8,64,216,512,1000,1728,4096 \
        --output "bench/results/relax-sweep-mixed-fp32-${SLURM_JOB_ID:-local}.json"
fi

if stage large; then
    echo "=== large structures: where does serial catch up with batched?"
    python -u -m bench.sweep_relax --model "$MODEL" --device gpu --precision fp32 --tools turbomace \
        --refill eager,auto --batching batched,serial --sizes 4096,8000,13824 --total-atoms 32768 \
        --output "bench/results/relax-sweep-large-fp32-${SLURM_JOB_ID:-local}.json"
fi

if stage tools; then
    echo "=== speed against size: turbomace vs torch-sim vs mace-torch"
    for prec in fp64 fp32; do
        python -u -m bench.sweep_relax --model "$MODEL" --device gpu --precision "$prec" \
            --tools turbomace,turbomace-torchsim,mace-torchsim,mace-ase --refill auto \
            --output "bench/results/relax-sweep-tools-$prec-${SLURM_JOB_ID:-local}.json"
    done
fi
