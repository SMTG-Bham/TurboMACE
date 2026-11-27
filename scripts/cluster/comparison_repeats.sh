#!/bin/bash
# Sourced by the A100 MD and relaxation comparison jobs.
comparison_repeats=${TM_BENCH_REPEATS:-1}
if [[ ! $comparison_repeats =~ ^[1-9][0-9]*$ ]] || (( comparison_repeats < 1 )); then
    echo "TM_BENCH_REPEATS must be a positive integer" >&2
    return 2
fi

repeat_comparison() {
    local name="$1-${SLURM_JOB_ID:-local}" repeat directory
    shift
    mkdir -p bench/results
    if [[ $comparison_repeats == 1 ]]; then
        python -u -m "$@" --output "bench/results/$name.json"
        return
    fi
    # Reserve a new directory before launching the first repeat. A requeued or concurrent
    # job must preserve the original evidence, including any interrupted set.
    directory="bench/results/$name"
    mkdir "$directory"
    for (( repeat=1; repeat<=comparison_repeats; repeat++ )); do
        python -u -m "$@" --output "$directory/$name-r$repeat.json"
    done
}
