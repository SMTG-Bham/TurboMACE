# Sourced by the Ice Lake job scripts of #318 round 2: environment, provenance, node-load check.
P=<project>
R=$P/scratch/2026-11/cpu-wave1/cpu-318-claims/r2
W=$P/wt/m318-icl
SETS=$W/bench/baselines
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp/m318-$SLURM_JOB_ID; mkdir -p $TMPDIR
trap 'rm -rf $TMPDIR' EXIT
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1 TM_BENCH_MODEL=$P/omat.tmace TM_PROJECT=$P
PY=$W/.venv-cluster/bin/python
echo "host $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ)"
echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
top -b -n1 | sed -n 7,12p
lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node[0-9]"
echo "worktree $W $(git -C $W rev-parse HEAD) changes: $(git -C $W status --porcelain | wc -l)"
cat /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
