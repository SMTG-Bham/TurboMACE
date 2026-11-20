#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318 CPU sets with the #283 procedure (scripts/cluster/cpu_gate.slurm, BASE=CAND, 3 interleaved rounds, one socket
# pinned), on the clean worktree wt/m318-<tag> (main 30d33575, built by its setup job; NOBUILD=1 here).
#   sbatch --partition=<p> --cpus-per-task=<all> --job-name=g318-<tag>-<label> measure_gate.sbatch <tag> <runs>
# runs (colon-separated): v4 v3 base (SrTiO3 matrix with TM_ISA unset / v3 / base), synthetic (#283 synthetic
# matrix), exact (SrTiO3 320-10985 atoms with radial="exact"). No --export: see env_node.sh.
set -o pipefail
TAG=${1:?tag}; RUNS=${2:?runs}
P=<project>
R=$P/scratch/2026-11/cpu-wave1/cpu-318-claims/r2
W=$P/wt/m318-$TAG
OUTSET=$R/set-$TAG-$SLURM_JOB_ID; mkdir -p $OUTSET $P/cache/tmp
export TMPDIR=$P/cache/tmp
echo "host $(hostname) job $SLURM_JOB_ID $(date -u +%FT%TZ) tag $TAG runs $RUNS"
echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
top -b -n1 | sed -n 7,14p
lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node[0-9]"
echo "worktree $W $(git -C $W rev-parse HEAD) changes: $(git -C $W status --porcelain | wc -l)"
case $TAG in icl) ENVS=scripts/cluster/env.sh;; *) ENVS=../../scratch/2026-11/cpu-wave1/cpu-318-claims/r2/env_node.sh;; esac
GATE="bash $W/scripts/cluster/cpu_gate.slurm"
COMMON="CAND=$W BASE=$W REPO=$W ENV_SH=$ENVS CACHES_SH=scripts/cluster/envs/_caches.sh ROUNDS=3 NOBUILD=1"
MODEL=$P/omat.tmace
for run in $(echo "$RUNS" | tr ':' ' '); do
  echo "##### run $run start $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  case $run in
    v4)        env $COMMON OUT=$OUTSET/srtio3-omat-v4 CONFIGS=cpu-real SKIP=sweep MODEL=$MODEL $GATE ;;
    v3)        env $COMMON TM_ISA=v3 OUT=$OUTSET/srtio3-omat-v3 CONFIGS=cpu-real SKIP=sweep MODEL=$MODEL $GATE ;;
    base)      env $COMMON TM_ISA=base OUT=$OUTSET/srtio3-omat-base CONFIGS=cpu-real SKIP=sweep MODEL=$MODEL $GATE ;;
    synthetic) env $COMMON OUT=$OUTSET/synthetic $GATE ;;
    exact)     env $COMMON OUT=$OUTSET/srtio3-omat-exact CONFIGS=$R/cpu-real-exact.json MODEL=$MODEL $GATE ;;
    *) echo "unknown run $run" ;;
  esac
  echo "##### run $run status $? end $(date -u +%FT%TZ)"
done
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
