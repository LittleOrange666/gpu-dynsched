#!/bin/bash
# Full sweep on one GPU (how the RTX 3090 / 4090 / 5070 Ti results were produced).
#
#   scripts/run_sweep.sh <gpu_id> <dev|full|full1m> [E1,E2,...]   # default E1-E7 (E7 needs data/*.mtx)
#
# Writes results/<tag>_<profile>.csv (+ .log, .env, .check.log, .gpumon), where <tag> is the
# 4-digit model number of the GPU (e.g. 4090). It refuses to start on a GPU that already runs a
# process (FORCE=1 to override) and logs every 30 s whether another process appears on the GPU,
# so contaminated runs can be spotted and repeated.
set -u
GPU=${1:?usage: run_sweep.sh <gpu_id> <dev|full|full1m> [experiments]}
PROFILE=${2:?usage: run_sweep.sh <gpu_id> <dev|full|full1m> [experiments]}
ONLY=${3:-E1,E2,E3,E4,E5,E6,E7}

cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # make CUDA's numbering match nvidia-smi's
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

NAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
TAG=$(echo "$NAME" | grep -oE '[0-9]{4}' | head -1)
TAG=${TAG:-gpu$GPU}
OUT=results/${TAG}_${PROFILE}
mkdir -p results

busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$UUID")
if [ "$busy" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "GPU $GPU ($NAME) already has $busy process(es); pick an idle GPU or set FORCE=1"
  exit 1
fi

{
  echo "gpu=$GPU name=$NAME profile=$PROFILE only=$ONLY omp=$OMP_NUM_THREADS start=$(date -Is)"
  nvidia-smi -i "$GPU" --query-gpu=driver_version,pstate,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv
} > "$OUT.env"

# Background monitor: other processes on this GPU, plus utilization / clock / temperature.
(
  while true; do
    other=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$UUID" |
            while IFS=, read -r _ pid; do u=$(ps -o user= -p $pid 2>/dev/null); [ "$u" != "$USER" ] && echo -n "$pid "; done)
    stat=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu,clocks.sm,temperature.gpu,power.draw --format=csv,noheader)
    echo "$(date +%T) [$stat] foreign=${other:-none}"
    sleep 30
  done
) > "$OUT.gpumon" 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

make -s
./build/dynsched --check --csv "build/check_${TAG}.csv" > "$OUT.check.log" 2>&1
tail -1 "$OUT.check.log"
grep -q "CHECK PASSED" "$OUT.check.log" || { echo "make check failed, see $OUT.check.log"; exit 2; }

MTX=()
if [[ ",$ONLY," == *",E7,"* ]]; then MTX=(--mtx $(ls data/*.mtx 2>/dev/null)); fi
time python3 scripts/sweep.py --profile "$PROFILE" --tag "$TAG" --out "$OUT.csv" --only "$ONLY" "${MTX[@]}" > "$OUT.log" 2>&1
rc=$?

echo "end=$(date -Is) sweep_rc=$rc" >> "$OUT.env"
n=$(grep -vc "foreign=none" "$OUT.gpumon")
echo "sweep rc=$rc, rows=$(($(wc -l < "$OUT.csv") - 1)), INVALID=$(grep -c INVALID "$OUT.log"), monitor samples with other GPU processes: $n"
exit $rc
