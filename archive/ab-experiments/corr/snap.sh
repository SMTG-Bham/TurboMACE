#!/bin/bash
# snap.sh TAG: freeze the worktree's python package (with the built _core*.so) for queued benchmarks
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
D=$W/build/snap/$1
rm -rf $D; mkdir -p $D/build
cp -r $W/python $D/python
ln -s $W/tests $D/tests
echo $D
