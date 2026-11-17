#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --job-name=b-cpu-312
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-312-lammps-cpu/build_lmp-%j.out
# #312: rebuild the candidate worktree (CPU), build libturbomace_lammps for x86-64-v4 from the candidate and the
# baseline sources (target only, under cache/cpu-312-lammps), the LAMMPS plugins against the BEAR Apps LAMMPS
# 22Jul2025 (lammps_env.sh), then run tests/interfaces/test_lammps.py with the default (portable) candidate library.
#   TESTS=0 skips the tests; TESTARGS overrides the pytest arguments.
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-312-lammps-cpu
WB=$P/wt/cpu-w3-base
C=$P/cache/cpu-312-lammps
HDR=$P/wt/lammps_src/src
mkdir -p $C
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
LENV="bash $W/scripts/cluster/lammps_env.sh"
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "cand $(git -C $W rev-parse --short HEAD) base $(git -C $WB rev-parse --short HEAD)"
git -C $W status --short
cd $W
echo "##### 1. candidate worktree (pip, portable libturbomace_lammps in build/cpu)"
if ! TURBOMACE_CUDA=OFF $W/.venv-cluster/bin/pip install -q --no-build-isolation -e . \
     -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -Cbuild-dir=$W/build/cpu > $C/pip-$SLURM_JOB_ID.log 2>&1; then
  echo "BUILD FAILED"; grep -nE "error" $C/pip-$SLURM_JOB_ID.log | head -30; exit 1
fi
grep -c "warning:" $C/pip-$SLURM_JOB_ID.log
ls -la $W/build/cpu/libturbomace_lammps.so
echo "##### 2. x86-64-v4 libraries (target turbomace_lammps only)"
lib() {  # name source
  cmake -S $2 -B $C/lib-$1 -DPython_EXECUTABLE=$W/.venv-cluster/bin/python -DTURBOMACE_CUDA=OFF \
    -DTURBOMACE_LAMMPS_MARCH=x86-64-v4 -DTURBOMACE_ISA_VARIANTS=OFF -DTURBOMACE_DISPERSION=OFF \
    -DBLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -DCMAKE_BUILD_TYPE=Release > $C/cfg-$1.log 2>&1 \
    || { echo "configure $1 failed"; tail -30 $C/cfg-$1.log; return 1; }
  cmake --build $C/lib-$1 --target turbomace_lammps -j 16 > $C/bld-$1.log 2>&1 \
    || { echo "build $1 failed"; grep -n error $C/bld-$1.log | head -30; return 1; }
  grep -c "warning:" $C/bld-$1.log
  ls -la $C/lib-$1/libturbomace_lammps.so
}
lib cand-v4 $W || exit 1
lib base-v4 $WB || exit 1
echo "##### 3. plugins"
plug() {  # name plugin-source library
  $LENV cmake -S $2/lammps -B $C/plug-$1 -DLAMMPS_HEADER_DIR=$HDR -DTURBOMACE_LAMMPS_LIBRARY=$3 \
    -DCMAKE_BUILD_TYPE=Release > $C/pcfg-$1.log 2>&1 || { echo "plugin configure $1 failed"; tail -30 $C/pcfg-$1.log; return 1; }
  $LENV cmake --build $C/plug-$1 -j 8 > $C/pbld-$1.log 2>&1 || { echo "plugin build $1 failed"; grep -n error $C/pbld-$1.log | head; return 1; }
  ls -la $C/plug-$1/turbomaceplugin.so
}
plug cand-port $W $W/build/cpu/libturbomace_lammps.so || exit 1
plug cand-v4 $W $C/lib-cand-v4/libturbomace_lammps.so || exit 1
plug base-v4 $WB $C/lib-base-v4/libturbomace_lammps.so || exit 1
plug base-port $WB $WB/build/cpu/libturbomace_lammps.so || exit 1
$LENV bash -c 'which lmp mpirun; lmp -h | sed -n 1,12p'
du -sh $C
if [ "${TESTS:-1}" = 1 ]; then
  echo "##### 4. tests/interfaces/test_lammps.py (portable candidate library) $(date +%T)"
  export TM_LAMMPS_PLUGIN=$C/plug-cand-port/turbomaceplugin.so
  export TM_LAMMPS_RUN="bash $W/scripts/cluster/lammps_env.sh mpirun --oversubscribe -np {n} lmp"
  $W/.venv-cluster/bin/python -m pytest -q -W ignore -p no:cacheprovider -rs ${TESTARGS:-tests/interfaces/test_lammps.py} 2>&1 | tail -40
  echo "##### 5. glue bit identity with the x86-64-v4 library $(date +%T)"
  export TM_LAMMPS_PLUGIN=$C/plug-cand-v4/turbomaceplugin.so
  $W/.venv-cluster/bin/python -m pytest -q -W ignore -p no:cacheprovider -rs tests/interfaces/test_lammps.py -k "glue or cpu" 2>&1 | tail -15
fi
echo "DONE $(date)"
