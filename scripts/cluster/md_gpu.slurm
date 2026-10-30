#!/bin/bash
# A100: batched MD (turbomace.md). Tests (tests/test_md.py, incl. the CUDA and foundation-model ones),
# then bench/compare_md.py on the strained set (turbomace.md vs torch-sim + TurboMACE vs ASE + TurboMACE,
# NVE / Langevin / Bussi) and bench/sweep_md.py (speed against size, incl. mace-torch through torch-sim
# and ASE), at fp64 and fp32.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/md_gpu.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
#   MD_STAGES=compare sbatch scripts/cluster/md_gpu.slurm   # only some stages: tests,compare,variants,tools
# Models as in the rest of TurboMACE: MACE-MP-0 medium for the tests (TM_QUAL_CHECKPOINT) and MACE-OMAT-0
# medium for the benchmarks (TM_BENCH_MODEL), fetched with mace_mp into $TM_MODEL_DIR (default
# build/models) if not there.
#SBATCH --job-name=tm-md
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=build/jobs/md-gpu-%j.out
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUTF8=1 LANG=C.UTF-8  # torch._inductor reads its templates with the locale codec
RUN="python -u"
echo "host $(hostname) commit $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi -L

echo "=== models"
MODELS=${TM_MODEL_DIR:-$PWD/build/models}
mkdir -p "$MODELS" build/jobs bench/results
fetch() {  # fetch <mace_mp name> <file>: save the raw mace-torch model once
    [ -f "$2" ] || python -c "
import sys, torch
from mace.calculators import mace_mp
torch.save(mace_mp(model=sys.argv[1], return_raw_model=True), sys.argv[2])" "$1" "$2" || echo "could not fetch $1"
}
fetch medium "$MODELS/mace-mp-0-medium.model"
fetch medium-omat-0 "$MODELS/mace-omat-0-medium.model"
export TM_QUAL_CHECKPOINT=${TM_QUAL_CHECKPOINT:-$MODELS/mace-mp-0-medium.model}
MODEL=${TM_BENCH_MODEL:-$MODELS/mace-omat-0-medium.model}
ls -la "$MODELS"
JOB=${SLURM_JOB_ID:-local}
STAGES=",${MD_STAGES:-tests,compare,variants,tools},"
stage() { [[ $STAGES == *",$1,"* ]]; }

if stage tests; then
    echo "=== tests"
    $RUN -m pytest -q -W ignore -p no:cacheprovider tests/test_md.py tests/test_compare_benchmarks.py -k "md" -rs
fi

if stage compare; then
    echo "=== compare_md: strained set, turbomace.md vs torch-sim vs ASE"
    for prec in fp64 fp32; do
        $RUN -m bench.compare_md --model "$MODEL" --set strained --count 256 --slow-count 8 --device gpu \
            --precision "$prec" --ensembles nve,nvt_langevin,nvt_bussi --steps 1000 --timestep 1.0 \
            --max-atoms 4096,32768 --output "bench/results/md-strained-$prec-$JOB.json"
    done
fi

if stage variants; then
    echo "=== sweep_md: turbomace variants against size (budget, log interval, skin, serial)"
    $RUN -m bench.sweep_md --model "$MODEL" --device gpu --precision fp32 --tools turbomace --steps 200 \
        --max-atoms 2048,8192,32768 --log-interval 1,10,100 --skin 0.3,0.5,1.0 --serial \
        --output "bench/results/md-sweep-variants-fp32-$JOB.json"
fi

if stage tools; then
    echo "=== sweep_md: speed against size, all tools"
    for prec in fp64 fp32; do
        $RUN -m bench.sweep_md --model "$MODEL" --device gpu --precision "$prec" --steps 200 --large \
            --output "bench/results/md-sweep-tools-$prec-$JOB.json"
    done
fi
