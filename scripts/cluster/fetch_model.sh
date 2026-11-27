#!/bin/bash
# Shared by cluster jobs after their Python environment is set.
fetch() {  # fetch <mace_mp name> <file>: publish only a complete checkpoint
    [[ -f "$2" ]] || python -c "
import os, sys, tempfile, torch
from pathlib import Path
from mace.calculators import mace_mp
target = Path(sys.argv[2])
with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
    partial = Path(scratch) / target.name
    torch.save(mace_mp(model=sys.argv[1], return_raw_model=True), partial)
    os.replace(partial, target)" "$1" "$2"
}

prepare_models() {
    local directory=$1
    mkdir -p "$directory"
    if [[ -z ${TM_QUAL_CHECKPOINT:-} ]]; then
        export TM_QUAL_CHECKPOINT="$directory/mace-mp-0-medium.model"
        fetch medium "$TM_QUAL_CHECKPOINT"
    fi
    MODEL=${TM_BENCH_MODEL:-$directory/mace-omat-0-medium.model}
    if [[ -z ${TM_BENCH_MODEL:-} ]]; then
        fetch medium-omat-0 "$MODEL"
    fi
}
