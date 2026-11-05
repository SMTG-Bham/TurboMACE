# sourced by r2_*.sh. run <threads> <pkg> <cpu_case args...>
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/bench/baselines/plan-2026-11
run() {
  local thr=$1 pkg=$2; shift 2
  echo "=== $(date +%T) $pkg thr=$thr $*"
  bash $D/r2_case.sh $thr $pkg "$@" 2>&1 | grep -E "^affinity|^median|^setup|^first call|rc=|Error|error:" | cut -c1-260
}
