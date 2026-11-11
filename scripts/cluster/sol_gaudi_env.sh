# Environment for TurboMACE on ASU Sol Gaudi2 nodes. Source it inside a Gaudi allocation:
#
#   salloc -p gaudi -q public -N1 -n1 --gpus=1 -c 18 -t 4:00:00   (or an sbatch job)
#   source scripts/cluster/sol_gaudi_env.sh
#
# Overrides: TM_ENV (Python environment prefix, default .conda/dev, built with
# build_tools/create_env.sh), TM_HABANA_LOGS (default /scratch/$USER/habana_logs).
_tm_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export TM_ENV=${TM_ENV:-$_tm_root/.conda/dev}
if [[ ! -x $TM_ENV/bin/python ]]; then
    echo "sol_gaudi_env: no Python environment at $TM_ENV. Build it with build_tools/create_env.sh, using" >&2
    echo "  PATH=/packages/apps/mamba/2.9.0/bin:\$PATH (module load mamba fails on the Gaudi nodes)." >&2
    return 1 2>/dev/null || exit 1
fi
export PATH=$TM_ENV/bin:$PATH
# The environment's libstdc++ must come first. Otherwise importing torch before turbomace loads the
# system libstdc++ (GCC 11) and the extension fails with "GLIBCXX_3.4.31 not found". libSynapse
# runs on the newer libstdc++ too.
export LD_LIBRARY_PATH=$TM_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# Habana runtime logs default to ~/.habana_logs, which counts against the home quota.
export HABANA_LOGS=${TM_HABANA_LOGS:-/scratch/$USER/habana_logs}
# kernel and recipe caches on scratch, next to the checkout's runtime build (an installed package would
# otherwise use ~/.cache/turbomace/gaudi, which counts against the home quota)
export TM_GAUDI_KCACHE=${TM_GAUDI_KCACHE:-$_tm_root/build/gaudi/kcache}
export TM_GAUDI_RCACHE=${TM_GAUDI_RCACHE:-$_tm_root/build/gaudi/rcache}
mkdir -p "$HABANA_LOGS"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/scratch/$USER/conda_pkgs}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/scratch/$USER/pip}

# Report the assigned card. Slurm lists /dev/accel/accelK minors; the Habana runtime acquires
# cards by module id, which differs from both the minor and the hl-smi index.
if [[ -n ${SLURM_JOB_GPUS:-} ]]; then
    _tm_mods=()
    for _k in ${SLURM_JOB_GPUS//,/ }; do
        _tm_mods+=("accel$_k=module$(cat /sys/class/accel/accel$_k/device/module_id 2>/dev/null || echo '?')")
    done
    echo "sol_gaudi_env: $(hostname) job ${SLURM_JOB_ID:-?} cards: ${_tm_mods[*]}" >&2
    unset _tm_mods _k
else
    echo "sol_gaudi_env: warning: SLURM_JOB_GPUS is unset; no Gaudi card is assigned to this shell" >&2
fi
unset _tm_root
