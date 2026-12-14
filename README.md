# Static, Dynamic, or Hardware? — Artifact

Code, scripts and raw results for the paper *Static, Dynamic, or Hardware? Revisiting Work
Distribution for Irregular Workloads on Four GPU Generations* (NTU-PP-MiniConf 2026, paper #29).

The benchmark assigns the rows of a CSR matrix to warps (one warp per row) with eight strategies
and measures time, SM idle fraction and correctness on any NVIDIA GPU. Each non-zero computes
`val*x[col]` followed by `K` dependent FMAs, so `K=0` is plain SpMV (memory-bound) and large `K`
is compute-bound.

| Strategy | Description |
|---|---|
| `hw` | whole grid launched; the hardware block scheduler assigns blocks |
| `static_block` | each warp takes a contiguous range of rows |
| `static_cyclic` | warp *w* takes rows *w*, *w+W*, *w+2W*, … |
| `dyn` | global `atomicAdd` queue, *G* rows per grab |
| `dyn_hier` | a block grabs a chunk of *G* × warps rows; its warps share it via shared memory |
| `dyn_guided` | chunk = max(*G*, remaining / warps), as in OpenMP `guided` |
| `dyn_nnz` | chunks cut by cost (nnz + 32 per row) instead of row count |
| `--order sorted` / `sorted_idx` | longest row first (LPT), by physical reordering or a permutation array |

Baselines: sequential CPU, OpenMP `static` / `dynamic`, and cuSPARSE SpMV.

## Layout

```
src/main.cu, src/workload.hpp   all kernels, timing, CPU reference check, CSV output; workload generators
tests/test_workload.cpp          host-only unit tests of the generators
tests/hw_probe.cu                per-block SM / start / end timestamps of the hw kernel (clock64)
tests/atomic_probe.cu            saturated rate of one atomicAdd queue counter
tests/coarse.cu                  hw with R consecutive rows per warp vs. static_cyclic (Table 6)
scripts/sweep.py                 experiment matrix E1-E7 (profiles dev / full / full1m)
scripts/run_sweep.sh             full sweep on one GPU with a monitor for other GPU processes
scripts/h100_jobs.sh             the H100 experiments split into 6-minute Slurm jobs (A-H)
scripts/run_atomic.sh            atomic counter rate + dyn / dyn_hier granularity sweep in one run
scripts/download_matrices.sh     the seven SuiteSparse matrices
scripts/plot.py                  exploratory plots and summary tables from the CSVs
scripts/make_figs.py             the paper's figures (writes figures/*.pdf)
results/                         raw CSVs behind the tables and figures in the paper
```

## Hardware and software used for the paper

| | RTX 3090 | RTX 4090 | RTX 5070 Ti | H100 SXM 80 GB |
|---|---|---|---|---|
| Architecture (CC) | Ampere (sm_86) | Ada (sm_89) | Blackwell (sm_120) | Hopper (sm_90) |
| SMs / L2 | 82 / 6 MB | 128 / 72 MB | 70 / 48 MB | 132 / 50 MB |
| SM clock during runs | ≈1.9 GHz | ≈2.5 GHz | ≈2.8 GHz | ≤1.98 GHz |
| Host CPU | Xeon Gold 5118 | Xeon Gold 5118 | Ryzen 7 9800X3D | 2× Xeon Platinum 8480 |
| OpenMP threads | 16 | 16 | 12 | 8 |
| OS | Linux (shared workstation) | Linux (shared workstation) | Ubuntu 24.04 on WSL2, Windows 11 | Linux (Slurm cluster) |
| Driver | 620.73.04 | 620.73.04 | 621.01 (Windows) | cluster default |
| CUDA / host compiler | 13.5 / gcc 16 | 13.5 / gcc 16 | 13.1 / gcc 13.3 | 12.4 / gcc 12.5 |

All builds use `-O3`. Python 3 with `pandas`, `numpy` and `matplotlib` is needed for the scripts.
The H100 ran only a subset of the experiments (see the paper, Section 3.4).

## Build and check

Requires CUDA 12.8 or newer for `sm_120`; 12.x is enough for the other architectures.

```bash
make                 # sm_86, sm_89, sm_90 and sm_120
make ARCH=sm_89      # one architecture only (faster)
make CUSPARSE=0      # without the cuSPARSE baseline
make test            # host-only unit tests, no GPU needed
make check           # every variant on the current GPU; must end with "CHECK PASSED"
make probe           # build/hw_probe, build/atomic_probe and build/coarse
```

If `nvcc` is not on `PATH`, pass it explicitly, e.g. `make NVCC=/usr/local/cuda/bin/nvcc`.

## Run

```bash
./build/dynsched --help
./build/dynsched --gen powerlaw --alpha 2.0 --variants dyn,dyn_hier --G 1,4,16,64 --K 0,32
./build/dynsched --mtx data/web-Google.mtx --order natural,sorted --csv out.csv
```

Every configuration is compared with a double-precision CPU reference; rows with `valid=0` are
wrong results and are dropped by the plotting scripts. Timings are CUDA-event medians of 15
repetitions after at least 200 ms of warm-up.

## Reproducing the results

| Paper | Experiment | Command | Result files |
|---|---|---|---|
| Table 3 (overall), Fig. 1, Tables 4–5 (skew), Fig. 4, Table 12 (LPT), Fig. 5 (largest row), Tables 13–14 (real matrices) | E1, E2, E5, E6, E7 at 4M rows | `scripts/run_sweep.sh <gpu> full` | `results/{3090,4090,5070ti}_full.csv`, `*_e7x.csv` |
| Fig. 2, Table 8 (granularity), Fig. 3, Table 10 (scaling), Table 11 (L2) | E3, E4 at 1M rows | `scripts/run_sweep.sh <gpu> full1m E3,E4` | `results/*_full1m.csv` |
| Table 6 (`hw` with *R* rows per warp) | coarsening | `build/coarse 4194304 16`, `build/coarse 1048576 64` | printed as CSV (see below) |
| §4.3 (`hw` block lifetimes, occupancy curve) | probe runs | `build/hw_probe <rows> <row_len> <threads> [K] [blocks_per_sm_cap]`, `dynsched --bps N` | `results/hwprobe_5070ti.csv` |
| Table 7 (Nsight Compute, H100) | job C | `scripts/h100_jobs.sh C` | `results/h100_ncu_hwprobe.log` |
| Table 9 (atomic rate and the 1 + D/R model) | atomic | `scripts/run_atomic.sh <tag>` | `results/atomic_<gpu>.csv`, `atomic_<gpu>_dyn.csv` |
| as-Skitter diagnosis (§4.8) | diag | `scripts/h100_jobs.sh G` (same commands on other GPUs) | `results/{5070ti,h100}_diag.csv` |
| All H100 numbers | jobs A–H | `scripts/h100_jobs.sh A` … `H` | `results/h100_*.csv` (`h100_e7x_*.csv`: job F, two matrices per file), `atomic_h100*.csv` |

`tests/coarse.cu` is a re-implementation of the one-off kernel behind Table 6: the `hw` kernel
body of `src/main.cu`, with each warp processing *R* consecutive rows. A rerun on the RTX 5070 Ti
(K=0, median of 15) reproduces the trend of the table, while absolute times vary by a few percent
between runs:

| Shape | R=1 | R=2 | R=4 | R=8 | static_cyclic |
|---|---|---|---|---|---|
| 4M×16, paper | 1.84 | 1.56 | 1.46 | 1.45 | 1.47 |
| 4M×16, `coarse` rerun | 1.71 | 1.49 | 1.45 | 1.45 | 1.47 |
| 1M×64, paper | 1.29 | 1.29 | 1.29 | 1.30 | 1.32 |
| 1M×64, `coarse` rerun | 1.29 | 1.31 | 1.29 | 1.30 | 1.32 |

Real-matrix experiments need `scripts/download_matrices.sh` first. A full sweep takes about
40–60 minutes per GPU; `--profile dev` is a quick subset, and `python3 scripts/sweep.py --dry-run`
prints the commands without running them.

To redraw the paper's figures from the included CSVs (no GPU needed):

```bash
python3 scripts/make_figs.py          # writes figures/{skew,granularity,scaling,lpt,maxdeg}.pdf
python3 scripts/plot.py results/5070ti_full.csv results/4090_full.csv results/3090_full.csv --out figs
```

## CSV columns

| Column | Meaning |
|---|---|
| `tag` | `<gpu>:<experiment>` |
| `device`, `sms_total`, `cc` | GPU name, SM count, compute capability (`CPU` for CPU baselines) |
| `workload`, `rows`, `nnz`, `alpha`, `layout`, `len_mean`, `len_cv`, `len_max` | workload and skew (CV = std / mean of row length) |
| `variant`, `G`, `order`, `K` | strategy, granularity, row order, extra FMAs per non-zero |
| `sms_req`, `sms_used`, `threads`, `blocks_per_sm` | requested / used SMs and launch shape |
| `ms_median`, `ms_min`, `ms_max` | kernel time over the repetitions |
| `prep_ms`, `chunk_ms` | sorting cost (`sorted`, `sorted_idx`) and `dyn_nnz` chunk-table cost, not included in `ms_*` |
| `idle_frac` | 1 − mean SM busy time / total time |
| `gflops`, `gbps` | effective FLOP rate and bandwidth |
| `max_rel_err`, `valid` | error against the CPU reference; `valid=0` marks a wrong result |

## License

MIT; see [LICENSE](LICENSE).
