#!/bin/bash
# extract Symmetrix JSONs (cache/sxjson/<model>.json); failures logged to cache/sxjson/<model>.err
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
cd $R/bench-plan-a/bench/plan/cache/sxjson
source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1; source $R/sxl/venv/bin/activate; export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
for spec in "off23s $R/models/MACE-OFF23_small.model 1 6 8" "off23m $R/models/MACE-OFF23_medium.model 1 6 8" \
  "mpa0 $R/models/mace-mpa-0-medium.model 38 22 8" "mp0b3 $R/../Li-S-N/mace/foundation_models/mace-mp-0b3-medium.model 38 22 8"; do
  set -- $spec; n=$1; m=$2; shift 2
  mkdir -p $n; (cd $n; symmetrix_extract_mace --model $m --atomic-numbers "$@" --output ../$n.json > ../$n.out 2> ../$n.err; echo "$n rc=$?"; ls)
done
