#!/bin/bash
# r2_setup.sh: build main (CPU only) into build/cpuonly, make the import overlay build/cpupy, export mpa0.tmace. Run on the node.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
WT=$R/bench-run2-cpu
source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1
source $R/tiling/.venv-cluster/bin/activate
mkdir -p $WT/build
cmake -S $WT -B $WT/build/cpuonly -DCMAKE_BUILD_TYPE=Release -DTURBOMACE_CUDA=OFF \
  -DBLAS_LIBRARIES=$EBROOTOPENBLAS/lib/libopenblas.so -DPython_EXECUTABLE=$R/tiling/.venv-cluster/bin/python3 \
  -Dnanobind_DIR=$R/tiling/.venv-cluster/lib/python3.12/site-packages/nanobind/cmake > $WT/build/cmake_cpu.log 2>&1 || { tail -20 $WT/build/cmake_cpu.log; exit 1; }
cmake --build $WT/build/cpuonly -j ${JOBS:-48} > $WT/build/build_cpu.log 2>&1 || { grep -E "error:" -A3 $WT/build/build_cpu.log | head -40; echo BUILD FAILED; exit 1; }
O=$WT/build/cpupy/turbomace; rm -rf $WT/build/cpupy; mkdir -p $O
for f in $WT/python/turbomace/*; do case $(basename $f) in _core*.so) ;; *) ln -s $f $O/ ;; esac; done
for f in $WT/build/cpuonly/_core*.so; do ln -s $f $O/; done
mkdir -p $WT/build/wtsite
cat > $WT/build/wtsite/sitecustomize.py <<'PY'
import sys
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in type(f).__module__.lower()
                    and "skbc" not in type(f).__module__.lower()]
for k in [k for k in sys.modules if k == "turbomace" or k.startswith("turbomace.")]:
    del sys.modules[k]
PY
export PYTHONPATH=$WT/build/wtsite:$WT/build/cpupy TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=
cd $WT
python -c "import turbomace,turbomace._core as c;print(turbomace.__file__, c.__file__)"
[ -f $R/models/mpa0.tmace ] || python -m turbomace.export.cli $R/models/mace-mpa-0-medium.model -o $R/models/mpa0.tmace
echo SETUP OK
