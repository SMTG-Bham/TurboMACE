#!/bin/bash
# Shared by cluster jobs after their Python environment and model directory are set.
fetch() {  # fetch <mace_mp name> <file>: save the raw mace-torch model once
    [ -f "$2" ] || python -c "
import sys, torch
from mace.calculators import mace_mp
torch.save(mace_mp(model=sys.argv[1], return_raw_model=True), sys.argv[2])" "$1" "$2" || echo "could not fetch $1"
}
