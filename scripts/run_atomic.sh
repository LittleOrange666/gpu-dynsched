#!/bin/bash
# Contention check (Table 9 of the paper): saturated rate R of the single queue counter (atomic_probe)
# and dyn / dyn_hier over G at 1M rows, alpha=2, in the same process session, so the prediction
# T(G=1) vs. N/R + T(best G) uses timings taken back to back on one GPU.
#   scripts/run_atomic.sh <tag> [extra dynsched args]     (run from the repository root after make; make probe)
# Output: results/atomic_<tag>.csv (probe) and results/atomic_<tag>_dyn.csv (dynsched)
set -eu
TAG=${1:?usage: run_atomic.sh <tag>}
shift
mkdir -p results
P=results/atomic_${TAG}.csv
D=results/atomic_${TAG}_dyn.csv
rm -f "$P" "$D"
./build/atomic_probe 1048576 256 15 > "$P"
./build/dynsched --gen powerlaw --alpha 2.0 --rows 1048576 --avg 16 --variants dyn,dyn_hier \
  --G 1,2,4,8,16,32,64,128,256 --K 0,32,256 --reps 15 --warmup 3 --cpu 0 --cusparse 0 \
  --csv "$D" --tag "$TAG:atomic" "$@" > /dev/null
./build/atomic_probe 1048576 256 15 | tail -n +2 >> "$P"   # second probe run: drift check
cat "$P"
