#!/bin/bash
# A100: batched MD (turbomace.md). Tests (tests/md/test_md.py, incl. the CUDA and foundation-model ones),
# then bench/compare_md.py on the strained set (turbomace.md vs torch-sim + TurboMACE vs ASE + TurboMACE,
# NVE / Langevin / Bussi) and bench/sweep_md.py (speed against size, incl. mace-torch through torch-sim
# and ASE), at fp64 and fp32.
#   sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/md_gpu.slurm
# TM_ENV: a Python environment with torch, ase, mace-torch, torch-sim and this TurboMACE installed. Pass it
# with --export: some clusters (BlueBEAR) do not copy the submitting shell's variables into the job.
#   MD_STAGES=compare sbatch scripts/cluster/md_gpu.slurm   # only some stages: tests,compare,variants,tools
# TM_BENCH_REPEATS: independent processes per measured workload (default 1).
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
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
source "$ROOT/scripts/cluster/comparison_repeats.sh"
module purge; module load bluebear
module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
ENV=${TM_ENV:?set TM_ENV to the Python environment (see the header)}
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUTF8=1 LANG=C.UTF-8  # torch._inductor reads its templates with the locale codec
echo "host $(hostname) commit $(git rev-parse --short HEAD) branch $(git rev-parse --abbrev-ref HEAD)"
nvidia-smi -L

echo "=== models"
source "$ROOT/scripts/cluster/fetch_model.sh"
prepare_models "${TM_MODEL_DIR:-$PWD/build/models}"
mkdir -p build/jobs
STAGES=",${MD_STAGES:-tests,compare,variants,tools},"
stage() { [[ $STAGES == *",$1,"* ]]; }

if stage tests; then
    echo "=== tests"
    python -u -m pytest -q -W ignore -p no:cacheprovider tests/md/test_md.py tests/bench/test_compare_benchmarks.py -k "md" -rs
fi

if stage compare; then
    echo "=== compare_md: strained set, turbomace.md vs torch-sim vs ASE"
    for prec in fp64 fp32; do
        repeat_comparison "md-strained-$prec" bench.compare_md --model "$MODEL" --set strained --count 256 --slow-count 8 --device gpu \
            --precision "$prec" --ensembles nve,nvt_langevin,nvt_bussi --steps 1000 --timestep 1.0 \
            --max-atoms 4096,32768
    done
fi

if stage variants; then
    echo "=== sweep_md: turbomace variants against size (budget, log interval, skin, serial)"
    repeat_comparison "md-sweep-variants-fp32" bench.sweep_md --model "$MODEL" --device gpu --precision fp32 --tools turbomace --steps 200 \
        --max-atoms 2048,8192,32768 --log-interval 1,10,100 --skin 0.3,0.5,1.0 --serial
fi

if stage tools; then
    echo "=== sweep_md: speed against size, all tools"
    for prec in fp64 fp32; do
        repeat_comparison "md-sweep-tools-$prec" bench.sweep_md --model "$MODEL" --device gpu --precision "$prec" --steps 200 --large
    done
fi
