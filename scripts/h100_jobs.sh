#!/bin/bash
# The H100 experiments, split into jobs that each fit a 6-minute, 1-GPU Slurm allocation.
# Run from the repository root, e.g.
#   srun -A <account> -p <partition> -N1 -n1 -c8 --gpus-per-node=1 -t 6:00 scripts/h100_jobs.sh A
# On our shared cluster timings differed up to 2x between jobs, so every comparison sits inside
# one job. Set NCU to the ncu binary if it is not on PATH (job C).
#   A: E3 + E4 at 1M rows (same settings as the full1m profile on the other GPUs; alpha=3 strong
#      scaling is left out to fit the time limit)
#   B: E3 at 4M rows (x = 16.8 MB fits the 50 MB L2: is there a 3090-style cliff?), E2 bimodal
#      and E2 powerlaw/random (hw vs. static vs. dyn under skew)
#   C: Nsight Compute on hw vs. static_cyclic, plus the hw occupancy curve (hw_probe)
#   D: E7 real matrices (needs data/*.mtx) and E6 largest-row sweep
#   E: E2 with the asc layout (alpha 3, 2, 1.6) and E5 LPT (random and asc); ~3 min, submit like D
#   F: E7 on com-Youtube, as-Skitter, cit-Patents, pwtk (MATS= picks a subset, CSV= the output)
#   G: diagnosis of dyn_nnz on as-Skitter: G sweep x K x natural/shuffled rows, plus --sms 35,70,all
#   H: atomic_probe (single-counter rate) plus dyn/dyn_hier over G at 1M rows (scripts/run_atomic.sh)
set -u
# sbatch runs a copy of this script from /var/spool, so prefer the submit directory
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
B=./build/dynsched
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.sm,memory.total --format=csv,noheader
date +%T
C="--reps 15 --warmup 3 --cpu-reps 1 --cpu 0 --cusparse 0"
V4="dyn,dyn_hier,dyn_guided,dyn_nnz"
GS="1,2,4,8,16,32,64,128,256,512,1024"
ALL="hw,static_block,static_cyclic,dyn,dyn_hier,dyn_guided,dyn_nnz"
case "$1" in
A)
  O="--csv results/h100_full1m.csv"; R=1048576
  for a in 3.0 2.0; do
    $B --gen powerlaw --alpha $a --rows $R --avg 16 --variants $V4 --G $GS --K 0,32,256,1024 $C $O --tag h100:E3
  done
  $B --gen powerlaw --alpha 2.0 --rows $R --avg 16 --variants static_block,static_cyclic,dyn,dyn_hier,dyn_nnz \
     --G 4,32 --sms pow2 --K 0,1024 $C $O --tag h100:E4
  S=$($B --info --gen uniform --rows 1000 | sed -n 's/.*SMS=\([0-9]*\).*/\1/p')
  for k in 1 2 4 8 16 32 64 $S; do
    s=$k; [ $k = $S ] && s=all
    $B --gen powerlaw --alpha 2.0 --rows $((R * k / S)) --avg 16 --variants static_cyclic,dyn,dyn_hier,dyn_nnz \
       --G 4,32 --sms $s --K 1024 $C $O --tag h100:E4:weak
  done ;;
B)
  O="--csv results/h100_full.csv"; R=4194304
  $B --gen powerlaw --alpha 2.0 --rows $R --avg 16 --variants $V4 --G $GS --K 0,32,256,1024 $C $O --tag h100:E3
  for hf in 0.0001 0.001 0.003; do
    $B --gen bimodal --heavy-frac $hf --heavy-len 4096 --rows $R --avg 16 --variants $ALL --G 16 --K 0,1024 $C $O --tag h100:E2
  done
  for a in 2.0 1.6; do
    $B --gen powerlaw --alpha $a --layout random --rows $R --avg 16 --variants $ALL --G 16 --K 0,1024 $C $O --tag h100:E2
  done ;;
C)
  NCU=${NCU:-ncu}
  M=gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed
  run() { # label kernel-regex args...
    lab=$1; k=$2; shift 2
    $NCU --metrics $M -k regex:$k --launch-skip 5 --launch-count 1 --csv \
        $B "$@" --cpu 0 --cusparse 0 --reps 1 --warmup 0 --K 0 2>/dev/null \
      | grep '^"[0-9]' | sed "s/^/\"$lab\",/"
  }
  U16="--gen uniform --rows 4194304 --avg 16"
  U64="--gen uniform --rows 1048576 --avg 64"
  P16="--gen powerlaw --alpha 2.0 --rows 4194304 --avg 16"
  run hw_u16 k_hw $U16 --variants hw
  run cyclic_u16 k_static $U16 --variants static_cyclic
  run hw_u64 k_hw $U64 --variants hw
  run cyclic_u64 k_static $U64 --variants static_cyclic
  run hw_p16 k_hw $P16 --variants hw
  run cyclic_p16 k_static $P16 --variants static_cyclic
  date +%T
  # hw block lifetimes / refill gaps, then time vs. resident 256-thread blocks per SM
  ./build/hw_probe 4194304 16 256
  ./build/hw_probe 1048576 64 256
  for len in 64 16; do
    for cap in 8 7 6 5 4 3 2; do ./build/hw_probe $((67108864 / len)) $len 256 0 $cap; done
  done ;;
D)
  # E7 real matrices (wiki-Talk first: its longest row bounds every scheduler by one SM's clock),
  # then E6 task-size ceiling at 4M rows
  O="--csv results/h100_e67.csv"
  for m in wiki-Talk web-Google roadNet-CA; do
    $B --mtx data/$m.mtx --variants $ALL --G 4,16,64 --K 0,1024 --order natural,sorted $C $O --tag h100:E7
  done
  date +%T
  for md in 1024 4096 16384 65536; do
    $B --gen powerlaw --alpha 2.0 --maxdeg $md --rows 4194304 --avg 16 --variants hw,static_cyclic,dyn,dyn_hier,dyn_nnz \
       --G 16 --K 0,1024 $C $O --tag h100:E6
  done ;;
E)
  # E2 with heavy rows clustered at the end (asc), then E5 longest-first ordering (LPT)
  O="--csv ${CSV:-results/h100_e25.csv}"; R=4194304
  for a in 3.0 2.0 1.6; do
    $B --gen powerlaw --alpha $a --layout asc --rows $R --avg 16 --variants $ALL --G 16 --K 0,1024 $C $O --tag h100:E2
  done
  date +%T
  for l in random asc; do
    $B --gen powerlaw --alpha 1.8 --layout $l --rows $R --avg 16 --variants $ALL --G 4,64 --K 0,1024 \
       --order natural,sorted $C $O --tag h100:E5
  done ;;
F)
  # E7 on four more SuiteSparse matrices (social, AS topology, citation, FEM)
  O="--csv ${CSV:-results/h100_e7x.csv}"
  for m in ${MATS:-com-Youtube as-Skitter cit-Patents pwtk}; do
    $B --mtx data/$m.mtx --variants $ALL --G 4,16,64 --K 0,1024 --order natural,sorted $C $O --tag h100:E7
  done ;;
G)
  # Why is dyn_nnz slow on as-Skitter (H100)? G sweep x K x (natural vs. shuffled rows), then
  # the same at K=1024 with only 70 SMs (the RTX 5070 Ti's count)
  O="--csv ${CSV:-results/h100_diag.csv}"; M=data/as-Skitter.mtx
  $B --mtx $M --variants hw,static_cyclic,dyn,dyn_nnz --G 1,2,4,8,16,32,64,128 --K 0,256,1024 \
     --order natural,shuffled --reps 10 --warmup 2 --cpu 0 --cusparse 0 $O --tag ${TAG:-h100}:diag
  date +%T
  $B --mtx $M --variants static_cyclic,dyn,dyn_nnz --G 4,16,64 --K 1024 --sms 35,70,all \
     --order natural --reps 10 --warmup 2 --cpu 0 --cusparse 0 $O --tag ${TAG:-h100}:diag:sms ;;
H)
  # Single-counter atomic rate vs. the dyn G=1 penalty, within this one job
  bash scripts/run_atomic.sh h100 ;;
*) echo "usage: $0 A|B|C|D|E|F|G|H"; exit 1 ;;
esac
date +%T
