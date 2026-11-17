# Create the clean measurement worktrees (detached at main 30d33575). Run through short.sbatch.
set -e
P=<project>
cd $P/TurboMACE
C=30d33575f758190d8166d8a9f2c703e52ad14c8f
git cat-file -e $C
for t in icl spr emr; do
  [ -d $P/wt/m318-$t ] || git worktree add -q --detach $P/wt/m318-$t $C
  echo "m318-$t $(git -C $P/wt/m318-$t rev-parse --short HEAD) status: $(git -C $P/wt/m318-$t status --porcelain | wc -l) changes"
done
