#!/bin/bash
# run several commands (separated by ';;' args) sequentially inside one locked bench call
cmd=()
for a in "$@"; do
  if [ "$a" == ";;" ]; then "${cmd[@]}"; cmd=(); else cmd+=("$a"); fi
done
[ ${#cmd[@]} -gt 0 ] && "${cmd[@]}"
