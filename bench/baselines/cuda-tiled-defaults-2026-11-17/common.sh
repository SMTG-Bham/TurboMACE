# sourced by a.sh and b.sh
D=<project>/scratch/2026-11/cuda-r2
F=$D/dflt
WTN=t105-ab
OFF="TM_REGEN_ONCE=0 TM_TILE_DEV_KEEP=0"
n=0
prof() {  # prof <label> <prof.py args>; environment in ENVS -> $OUT/runs.jsonl
  local label=$1; shift; n=$((n + 1))
  echo "=== $label ${ENVS:-} | $* $(date +%T)"
  ( . $D/bin/env.sh $WTN; export RAW=$OUT; for kv in ${ENVS:-}; do export "$kv"; done
    timeout 3000 python $F/prof.py "$@" < /dev/null > $OUT/$n-$label.out 2> $OUT/$n-$label.err; echo "rc=$?" )
  grep -E "LG_JSON" $OUT/$n-$label.out | sed "s/^LG_JSON /LG_JSON {\"label\": \"$label\", \"env\": \"${ENVS:-}\", /" | tee -a $OUT/runs.jsonl | python3 $F/res.py
  grep -E "rror|Traceback|Killed" $OUT/$n-$label.err | tail -3
}
cap() {  # cap <label> <cap.py args>; environment in ENVS -> $OUT/cap.jsonl
  local label=$1; shift; n=$((n + 1))
  echo "=== $label ${ENVS:-} | $* $(date +%T)"
  ( . $D/bin/env.sh $WTN; export LABEL=$label; for kv in ${ENVS:-}; do export "$kv"; done
    timeout 3000 python $F/cap.py "$@" < /dev/null > $OUT/$n-$label.out 2> $OUT/$n-$label.err; echo "rc=$?" )
  grep -E "^CALL" $OUT/$n-$label.out | cut -c1-330
  grep -E "CAP_JSON" $OUT/$n-$label.out | tee -a $OUT/cap.jsonl | cut -c1-900
  grep -E "rror|Traceback|Killed" $OUT/$n-$label.err | tail -3
}
