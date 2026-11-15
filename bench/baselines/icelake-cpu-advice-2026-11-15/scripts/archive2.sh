# #318 round 2: copy finished results of r2/ into the worktree's archived sets, paths and names removed.
#   sbatch --job-name=arch2-318 short.sbatch <this file> <part> [args]
# parts: gate <tag> <jobid> <runs:colon> <setdir>   advice <name> <files...>   (advice files land in
# icelake-cpu-advice-2026-11-15/<name>/)
set -e
P=<project>
W=$P/wt/cpu-318-claims
R=$P/scratch/2026-11/cpu-wave1/cpu-318-claims/r2
BL=$W/bench/baselines
clean() {  # clean <src> <dst>
  sed -e "s#$P/wt/m318-[a-z]*#<worktree>#g" -e "s#$W#<worktree>#g" -e "s#$P#<project>#g" -e "s#<bear-apps>#<bear-apps>#g" \
      -e "s#/rds/homes/[a-z]/[a-z0-9]*#<home>#g" -e "s#<user>#<user>#g" -e "s#<account>#<account>#g" "$1" > "$2"
}
part=$1; shift
case $part in
  gate)
    tag=$1 job=$2 runs=$3 set=$4
    for run in $(echo $runs | tr ':' ' '); do
      src=$R/set-$tag-$job/$run; dst=$BL/$set/$run
      [ -d $src ] || { echo "missing $src"; continue; }
      rm -rf $dst; mkdir -p $dst
      for f in base.json compare.json table.md gate.json environment.txt runs.jsonl; do
        [ -f $src/$f ] && clean $src/$f $dst/$f || echo "missing $run/$f"
      done
      echo "$set/$run from job $job"
    done ;;
  advice)
    name=$1; shift
    dst=$BL/icelake-cpu-advice-2026-11-15/$name; mkdir -p $dst
    for f in "$@"; do clean $R/$f $dst/$(basename $f); echo "$name/$(basename $f)"; done ;;
esac
echo "left-over strings:"; grep -rl -e '/rds/' -e <user> -e scanlodo $BL/icelake-cpu-controlled-2026-11-15 $BL/icelake-cpu-advice-2026-11-15 2>/dev/null || echo none
