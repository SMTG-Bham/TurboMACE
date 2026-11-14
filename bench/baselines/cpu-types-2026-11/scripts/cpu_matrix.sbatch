#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-315-other-cpus/%x-%j.out
# #315: build the engine on this node type with its own BEAR 2024a tree, test it, and time the #283 SrTiO3 matrix
# (MACE-OMAT-0 medium) for several ISA builds and switches, interleaved, one socket pinned.
#   sbatch --partition=<p> [--exclusive --cpus-per-task=N --mem=..] cpu_matrix.sbatch <spr|emr|icl> <prep|time> [KEY=value ...]
# (arguments, not --export: with --export=ALL the job inherits the login node's BB_APPS_BASE and loads the EL8-ice tree)
# MODE=prep: builds, targeted tests and the correctness comparison of the variants (shared node is fine).
# MODE=time: builds (incremental), the comparison again, then the timing rounds (exclusive node).
# Options: SIZES (40:320:1080:10985) THREADS (1:16) PRECS (fp64:fp32) ROUNDS (3) VARIANTS (all) PROFILE (1)
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-315-other-cpus
S=$P/scratch/2026-11/cpu-wave1/cpu-315-other-cpus
TAG=${1:?usage: cpu_matrix.sbatch <spr|emr|icl> <prep|time> [KEY=value ...]}; MODE=${2:-time}; for kv in "${@:3}"; do export "$kv"; done
R=$S/run-$TAG-$MODE-$SLURM_JOB_ID; mkdir -p "$R"
exec > >(tee "$R/log.txt") 2>&1
BENCH=$P/scratch/2026-11/supervisor/cpu_case_bench.py
DEPS=$P/wt/.venv-deps-2026-11/lib/python3.12/site-packages
source $S/env_node.sh > "$R/env.log" 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
export TM_BENCH_MODEL=$P/omat.tmace
BASEPP=$PYTHONPATH
NP=${SLURM_CPUS_PER_TASK:-$(nproc)}

echo "##### provenance"
echo "host $(hostname) partition $SLURM_JOB_PARTITION job $SLURM_JOB_ID mode $MODE $(date)"
echo "worktree $W commit $(git -C $W rev-parse HEAD)"; git -C $W status --short | head -20
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node|L1d|L2|L3|MHz"
echo "flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|fma|avx512f|avx512bw|avx512vl|avx512_fp16|avx512_bf16|amx_tile|avx_vnni)$' | tr '\n' ' ')"
echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)  THP $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
echo "load average $(cut -d' ' -f1-3 /proc/loadavg)  cpus in job $NP  nproc $(nproc)"
grep -E "^ +[0-9]+\)" "$R/env.log" | tr -s ' ' | tr '\n' ' '; echo
echo "gcc $(gcc --version | head -1)  cmake $(cmake --version | head -1)  python $(which python3)"
echo "OpenBLAS $EBROOTOPENBLAS"
numactl -H 2>/dev/null | head -4 || echo "no numactl"

build() {  # build <suffix> <launcher env or empty> <targets...>
  local sfx=$1 lenv=$2; shift 2
  local bdir=$W/build/cpu-$TAG$sfx t0=$(date +%s) extra=()
  [ -n "$lenv" ] && extra=("-DCMAKE_CXX_COMPILER_LAUNCHER=/bin/bash;$S/w512cc.sh")
  # a build directory configured with another tree's compiler is started afresh
  [ -f $bdir/CMakeCache.txt ] && ! grep -q "$EBROOTGCCCORE" $bdir/CMakeCache.txt && { echo "removing $bdir (other tree)"; rm -rf $bdir; }
  ( export PYTHONPATH=$DEPS:$BASEPP
    [ -n "$lenv" ] && export $lenv
    cmake -S $W -B $bdir -DCMAKE_BUILD_TYPE=Release -DTURBOMACE_CUDA=OFF -DTURBOMACE_LAMMPS_LIB=OFF \
      -DBLAS_LIBRARIES=$EBROOTOPENBLAS/lib/libopenblas.so -DPython_EXECUTABLE=$(which python3) "${extra[@]}" \
      > "$R/build$sfx.log" 2>&1 \
    && cmake --build $bdir -j $NP $(for t in "$@"; do echo --target $t; done) >> "$R/build$sfx.log" 2>&1 ) \
    || { echo "##### BUILD $sfx FAILED"; grep -nE "error" "$R/build$sfx.log" | head -30; tail -20 "$R/build$sfx.log"; exit 1; }
  echo "build$sfx ok in $(( $(date +%s) - t0 )) s ($bdir); warnings $(grep -c 'warning:' "$R/build$sfx.log")"
}
stage() {  # stage <name> <dir holding _core_v4 or empty>: the Python package with this node type's extensions
  local d=$R/stage-$1
  mkdir -p $d; cp -r $W/python/turbomace $d/; rm -rf $d/turbomace/__pycache__
  cp $W/build/cpu-$TAG/_core*.so $d/turbomace/
  [ -n "$2" ] && cp $2/_core_v4*.so $d/turbomace/
  echo "$d"
}
echo "##### builds $(date +%T)"
build "" "" all
build -w512 "W512_PREFER=1 W512_SIMD=1" _core_v4
build -s64 "W512_SIMD=1" _core_v4
ST_main=$(stage main ""); ST_w512=$(stage w512 $W/build/cpu-$TAG-w512); ST_s64=$(stage s64 $W/build/cpu-$TAG-s64)
for b in "" -w512 -s64; do echo "zmm instructions in _core_v4 of build$b: $(objdump -d $W/build/cpu-$TAG$b/_core_v4*.so | grep -c zmm)"; done
# variants: name stage env...
declare -A VST VENV
VST[v4]=main;    VENV[v4]="TM_ISA=v4"
VST[v3]=main;    VENV[v3]="TM_ISA=v3"
VST[base]=main;  VENV[base]="TM_ISA=base"
VST[v4lin0]=main; VENV[v4lin0]="TM_ISA=v4 TM_LIN_KERNEL=0"
VST[v4w512]=w512; VENV[v4w512]="TM_ISA=v4"
VST[v4s64]=s64;  VENV[v4s64]="TM_ISA=v4"
VST[v4chk]=main; VENV[v4chk]="TM_ISA=v4 CHUNK_ALT"
VARS=$(echo "${VARIANTS:-v4:v3:base:v4lin0:v4w512:v4s64:v4chk}" | tr ':' ' ')
venv_of() {  # venv_of <variant> <precision>: the environment settings of a variant (the chunk width swaps per precision)
  local e=${VENV[$1]}
  [ "$2" = fp64 ] && e=${e/CHUNK_ALT/TM_SYMCON_CHUNK=32} || e=${e/CHUNK_ALT/TM_SYMCON_CHUNK=16}
  echo "$e"
}
pyrun() {  # pyrun <variant> <precision> <threads> <cmd...>
  local v=$1 prec=$2 T=$3; shift 3
  local st=$R/stage-${VST[$v]}
  env $(venv_of $v $prec) PYTHONPATH=$st:$BASEPP:$DEPS OMP_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close \
    numactl --cpunodebind=0 --membind=0 python3 "$@"
}

echo "##### automatic choice $(date +%T)"
PYTHONPATH=$ST_main:$BASEPP:$DEPS python3 -c "
from turbomace import _isa; print('auto selects', _isa.name, _isa.cpu.__file__)
import numpy, ase; print('numpy', numpy.__version__, 'ase', ase.__version__)"

echo "##### correctness of the variants (320 atoms, one thread each; reference v4) $(date +%T)"
mkdir -p $R/dumps
for prec in fp64 fp32; do for v in $VARS; do
  ( cd $R && pyrun $v $prec 4 $S/variant_dump.py $prec 320 $R/dumps/$v-$prec.npz ) 2>&1 | grep -E "DUMP|Error|error" | head -5
done; done
PYTHONPATH=$BASEPP:$DEPS python3 $S/compare_dumps.py $R/dumps

if [ "$MODE" = prep ]; then
  echo "##### targeted tests on this node type $(date +%T)"
  cd $W
  runt() { echo "### pytest [$1] $2"; env $1 PYTHONPATH=$ST_main:$BASEPP:$DEPS OMP_NUM_THREADS=4 timeout 1800 python3 -m pytest -q -W ignore -p no:cacheprovider $2 2>&1 | tail -6; }
  runt "TM_PYTEST=1" "tests/backends/cpu/test_isa.py tests/backends/cpu/test_cpu_linear_tasks.py tests/backends/cpu/test_cpu_activations.py"
  runt "TM_ISA=v3" "tests/backends/cpu/test_cpu_activations.py"
  runt "TM_ISA=base" "tests/backends/cpu/test_cpu_activations.py"
  runt "TM_PYTEST=1" "tests/backends/cpu/test_cpu_symcon.py"
  runt "TM_PYTEST=1" "tests/backends/cpu/test_cpu_fp32.py"
  echo "DONE $(date)"; exit 0
fi

echo "##### timing: ${ROUNDS:-3} interleaved rounds (variant order rotated per round) $(date +%T)"
SIZES=$(echo "${SIZES:-40:320:1080:10985}" | tr ':' ',')
THREADS=$(echo "${THREADS:-1:16}" | tr ':' ' ')
PRECS=$(echo "${PRECS:-fp64:fp32}" | tr ':' ' ')
OUT=$R/timing.jsonl
VA=($VARS); NV=${#VA[@]}
for rep in $(seq 1 ${ROUNDS:-3}); do for prec in $PRECS; do for T in $THREADS; do
  for i in $(seq 0 $((NV - 1))); do
    v=${VA[$(( (i + rep - 1) % NV ))]}
    ( cd $R && pyrun $v $prec $T $BENCH --tag $v --precision $prec --sizes $SIZES ) 2>&1 | tee -a $OUT | \
      python3 -c "
import sys, json
for l in sys.stdin:
    if not l.startswith('RESULT '):
        if 'rror' in l: print(l.rstrip())
        continue
    r = json.loads(l[7:])
    print(f\"R $rep {r['tag']:<7s} {r['isa']:<4s} {r['precision']} {r['atoms']:>6d} t{r['threads']:<2d} med {r['median_ms']:10.3f} spr {r['spread_pct']:5.1f}% E {r['energy_per_atom']:.10f}\", flush=True)"
  done
done; done; done
echo "##### summary: median of the round medians (ms), round range, ratio to v4 $(date +%T)"
PYTHONPATH=$BASEPP:$DEPS python3 - "$OUT" <<'EOF'
import sys, json, statistics as st
rows = {}
for l in open(sys.argv[1]):
    if l.startswith("RESULT "):
        r = json.loads(l[7:]); rows.setdefault((r["precision"], r["atoms"], r["threads"]), {}).setdefault(r["tag"], []).append(r["median_ms"])
for k in sorted(rows):
    ref = st.median(rows[k]["v4"]) if "v4" in rows[k] else None
    for tag, xs in rows[k].items():
        m = st.median(xs)
        rat = f"{m / ref:6.3f}" if ref else "   -  "
        print(f"S {k[0]} {k[1]:>6d} t{k[2]:<2d} {tag:<7s} {m:11.3f} [{min(xs):.3f}-{max(xs):.3f}] x{rat} n{len(xs)}")
EOF
if [ "${PROFILE:-1}" = 1 ]; then
  echo "##### per-op profiles, one run each, 1080 atoms $(date +%T)"
  for prec in $PRECS; do for T in $THREADS; do for v in v4 v3 base v4lin0; do
    ( cd $R && pyrun $v $prec $T $BENCH --tag $v --precision $prec --sizes 1080 --profile --top 12 ) 2>&1 | grep -v "^RESULT" | grep -v "^PROFILE" | tail -16
  done; done; done
fi
echo "DONE $(date)"
# the time-mode jobs 61720038 and 61720039 stayed RUNNING for hours after this line: end explicitly
exec >&- 2>&-
exit 0
