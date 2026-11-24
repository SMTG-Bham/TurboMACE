#!/bin/bash
# Extract Symmetrix-XL 0.1.2 JSON models for the competitor matrix into bench/plan/cache/sxjson012/<model>.json
# (each release extracts its own; black box: the package's own CLI). Run inside scripts/cluster/envs/sx012.sh:
#   bash scripts/cluster/envs/sx012.sh bash bench/plan/sx_extract.sh
set -o pipefail
ROOT=${TM_PROJECT:?run inside scripts/cluster/envs/sx012.sh (it exports TM_PROJECT, the project root)}
OUT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cache/sxjson012
mkdir -p "$OUT"
extract() {  # name, model path, atomic numbers...
  local n=$1 m=$2; shift 2
  [ -f "$OUT/$n.json" ] && { echo "$n: exists"; return; }
  (cd "$OUT" && symmetrix_extract_mace --model "$m" --atomic-numbers "$@" --output "$n.json" > "$n.out" 2> "$n.err";
   echo "$n rc=$?"; tail -2 "$n.err")
}
extract omat0 $ROOT/models/mace-omat-0-medium.model 8 22 38
extract mpa0 $ROOT/models/mace-mpa-0-medium.model 1 8 22 38
ls -la "$OUT"
