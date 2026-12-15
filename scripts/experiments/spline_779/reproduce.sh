#!/usr/bin/env bash
# Run in a disposable CUDA build with inspect.patch applied, from the repository root.
set -euo pipefail
mp0=$1
mpa0=$2
omat=$3
out=$4
d="$PWD/scripts/experiments/spline_779"
mkdir "$out"
mkdir "$out"/{forward,receivers,dumps}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TM_TEST_PACK_FP32=1 TM_FWD_CPT=2 TM_FWD_STAGE=0 TM_CUDA_ALLOCATOR=torch
python -m pytest -q -W error "$d/test_extrema.py"
nvcc -std=c++17 -O3 -arch=sm_100 -shared -Xcompiler -fPIC "$d/decode.cu" -o "$out/decode.so"
for model in mpa0 mp0 omat; do
    cases=(si8 oxide)
    if [[ $model == omat ]]; then cases=(alloy); fi
    TM_TEST_PACK_INSPECT=1 TM_MX_H16=2 TM_TEST_PACK_DUMP="$out/dumps/$model" \
        python "$d/cases.py" "${!model}" fp32 "$out/dumps" "$model" "${cases[@]}" --dump
    if [[ $model == mp0 ]]; then continue; fi
    for mode in 0 2 1; do
        TM_TEST_PACK_INSPECT=1 TM_PROFILE=1 TM_MX_H16=$mode \
            python "$d/prepare.py" "${!model}" "${cases[@]}" > "$out/$model-$mode.log" 2>&1
    done
done
for width in 1 4 8 16 32; do
    python "$d/extrema.py" "$out/dumps" --width "$width" > "$out/width-$width.jsonl"
done
python "$d/decode.py" "$out/decode.so" "$out/dumps" > "$out/decode.jsonl"
for group in forward receivers; do
    dir="$out/$group"
    for model in mpa0 omat; do
        cases=(si4 si8 oxide cutoff contact)
        if [[ $model == omat ]]; then cases=(alloy cutoff contact); fi
        for prec in fp32 mixed exact; do
            arms=(0a 2a 2b 0b)
            if [[ $group == receivers ]]; then
                if [[ $prec != fp32 ]]; then continue; fi
                arms=(0a 1a 1b 0b)
            elif [[ $prec == exact ]]; then
                arms=(0a)
            fi
            for arm in "${arms[@]}"; do
                tag="$model-$prec-$arm"
                TM_MX_H16="${arm:0:1}" python "$d/probe.py" "${!model}" "$prec" \
                    "$dir" "$tag" "${cases[@]}" > "$dir/$tag.jsonl"
            done
        done
    done
done
TM_MX_H16=0 python "$d/probe.py" "$mpa0" exact "$out/receivers" mpa0-exact-0a oxide \
    > "$out/receivers/mpa0-exact-0a.jsonl"
python "$d/qualify.py" "$out/forward" --receivers "$out/receivers" > "$out/paired.md"
