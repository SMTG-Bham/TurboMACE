#!/bin/bash
# install the built modules without truncating files that running processes have mapped
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
for f in $W/build/cuda/_core*.so; do cp --remove-destination $f $W/python/turbomace/; done; ls -la $W/python/turbomace/_core*.so
