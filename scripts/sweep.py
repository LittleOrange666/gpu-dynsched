#!/usr/bin/env python3
"""Run the experiment matrix and append everything to one CSV.

    python scripts/sweep.py --profile dev                 # quick iteration on the 5070 Ti
    python scripts/sweep.py --profile full --tag 5070ti   # final runs on the 5070 Ti
    python scripts/sweep.py --profile full --tag h100     # final runs on H100 (one Slurm job)
    python scripts/sweep.py --only E3,E4 --dry-run        # show the commands only
    python scripts/sweep.py --only E7 --mtx data/web-Google.mtx data/soc-LiveJournal1.mtx

Each experiment is one binary invocation, so a workload is generated and copied to the GPU once.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_BIN = os.path.join(ROOT, "build", "dynsched.exe" if os.name == "nt" else "dynsched")
if os.name == "nt" and not os.path.exists(DEFAULT_BIN):
    DEFAULT_BIN = os.path.join(ROOT, "build", "Release", "dynsched.exe")

ALL_VARIANTS = "hw,static_block,static_cyclic,dyn,dyn_hier,dyn_guided,dyn_nnz"
# K: extra FMAs per nonzero. On the 5070 Ti K<=128 is still memory-bound, K=256 is roughly
# balanced, K=1024 is clearly compute-bound (Stage 1 calibration).
K_MAIN = "0,1024"

PROFILES = {
    # rows: problem size; reps: GPU timing repetitions
    "dev": dict(rows=1 << 20, reps=5, warmup=2, cpu_reps=1),
    "full": dict(rows=1 << 22, reps=15, warmup=3, cpu_reps=3),
    # full statistics at 1M rows: x (4 MB) fits even the RTX 3090's 6 MB L2 (L2 control, Stage 4)
    "full1m": dict(rows=1 << 20, reps=15, warmup=3, cpu_reps=3),
}


def experiments(p, sms_total, mtx_files):
    R = p["rows"]
    common = ["--reps", p["reps"], "--warmup", p["warmup"], "--cpu-reps", p["cpu_reps"]]
    E = {}

    # E1 baselines: speedup vs CPU (seq / OpenMP) and cuSPARSE, no-skew vs skewed
    E["E1"] = [
        ["--gen", "uniform", "--rows", R, "--avg", 16, "--variants", ALL_VARIANTS, "--G", 16,
         "--K", "0,256,1024", "--order", "natural", "--cpu", 1, "--cusparse", 1],
        ["--gen", "powerlaw", "--alpha", 2.0, "--rows", R, "--avg", 16, "--variants", ALL_VARIANTS, "--G", 16,
         "--K", "0,256,1024", "--order", "natural,sorted", "--cpu", 1, "--cusparse", 1],
    ]
    # E2 skew sweep: how imbalance grows with skew, for each assignment policy
    E["E2"] = []
    for layout in ["random", "asc"]:
        for a in [3.0, 2.5, 2.0, 1.8, 1.6]:
            E["E2"].append(["--gen", "powerlaw", "--alpha", a, "--layout", layout, "--rows", R, "--avg", 16,
                            "--variants", ALL_VARIANTS, "--G", 16, "--K", K_MAIN, "--cpu", 0, "--cusparse", 0])
    for hf in [0.0001, 0.001, 0.003]:  # heavy share of nnz ~3%, 26%, 77%; 1% would exceed avg=16
        E["E2"].append(["--gen", "bimodal", "--heavy-frac", hf, "--heavy-len", 4096, "--rows", R, "--avg", 16,
                        "--variants", ALL_VARIANTS, "--G", 16, "--K", K_MAIN, "--cpu", 0, "--cusparse", 0])
    # E3 granularity: atomic-contention vs balance trade-off, flat vs hierarchical queue
    E["E3"] = [
        ["--gen", "powerlaw", "--alpha", a, "--rows", R, "--avg", 16, "--variants", "dyn,dyn_hier,dyn_guided,dyn_nnz",
         "--G", "1,2,4,8,16,32,64,128,256,512,1024", "--K", "0,32,256,1024", "--cpu", 0, "--cusparse", 0]
        for a in [3.0, 2.0]
    ]
    # E4a strong scaling over SMs
    E["E4"] = [
        ["--gen", "powerlaw", "--alpha", a, "--rows", R, "--avg", 16,
         "--variants", "static_block,static_cyclic,dyn,dyn_hier,dyn_nnz", "--G", "4,32", "--sms", "pow2",
         "--K", K_MAIN, "--cpu", 0, "--cusparse", 0]
        for a in [3.0, 2.0]
    ]
    # E4b weak scaling: rows proportional to SMs used
    E["E4"] += [
        ["--gen", "powerlaw", "--alpha", 2.0, "--rows", max(1, R * k // sms_total), "--avg", 16,
         "--variants", "static_cyclic,dyn,dyn_hier,dyn_nnz", "--G", "4,32", "--sms", k if k < sms_total else "all",
         "--K", 1024, "--cpu", 0, "--cusparse", 0, "--tag-suffix", "weak"]
        for k in pow2_upto(sms_total)
    ]
    # E5 longest-first (LPT): when does sorting pay for itself?
    E["E5"] = [
        ["--gen", "powerlaw", "--alpha", 1.8, "--layout", layout, "--rows", R, "--avg", 16,
         "--variants", ALL_VARIANTS, "--G", "4,64", "--K", K_MAIN, "--order", "natural,sorted,sorted_idx",
         "--cpu", 0, "--cusparse", 0]
        for layout in ["random", "asc"]
    ]
    # E6 task-size ceiling: the biggest single task bounds every row-level scheduler (Amdahl)
    E["E6"] = [
        ["--gen", "powerlaw", "--alpha", 2.0, "--maxdeg", m, "--rows", R, "--avg", 16,
         "--variants", "hw,static_cyclic,dyn,dyn_hier,dyn_nnz", "--G", 16, "--K", K_MAIN, "--cpu", 0, "--cusparse", 0]
        for m in [1024, 4096, 16384, 65536]
    ]
    # E7 real matrices (SuiteSparse); pass files with --mtx
    E["E7"] = [
        ["--mtx", f, "--variants", ALL_VARIANTS, "--G", "4,16,64", "--K", K_MAIN,
         "--order", "natural,sorted", "--cpu", 1, "--cusparse", 1]
        for f in mtx_files
    ]
    return {k: [[*c, *common] for c in v] for k, v in E.items()}


def pow2_upto(n):
    k, out = 1, []
    while k < n:
        out.append(k)
        k *= 2
    out.append(n)
    return out


def query_sms(binary):
    out = subprocess.run([binary, "--info", "--gen", "uniform", "--rows", "1000"],
                         capture_output=True, text=True, check=True).stdout
    m = re.search(r"SMS=(\d+)", out)
    if not m:
        sys.exit("could not read SM count:\n" + out)
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--profile", choices=PROFILES, default="dev")
    ap.add_argument("--only", default="E1,E2,E3,E4,E5,E6", help="comma list, e.g. E1,E3 (E7 needs --mtx)")
    ap.add_argument("--tag", default="", help="label stored in the CSV, e.g. 5070ti / h100")
    ap.add_argument("--out", default=None, help="CSV path (default results/<tag>_<profile>.csv)")
    ap.add_argument("--mtx", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    sms = 0 if a.dry_run and not os.path.exists(a.bin) else query_sms(a.bin)
    sms = sms or 70
    out = a.out or os.path.join(ROOT, "results", f"{a.tag or 'run'}_{a.profile}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    exps = experiments(PROFILES[a.profile], sms, a.mtx)
    chosen = [e.strip() for e in a.only.split(",") if e.strip()]
    if a.mtx and "E7" not in chosen:
        chosen.append("E7")

    jobs = []
    for e in chosen:
        for args in exps[e]:
            args = [str(x) for x in args]
            tag = f"{a.tag}:{e}"
            if "--tag-suffix" in args:
                i = args.index("--tag-suffix")
                tag += ":" + args[i + 1]
                del args[i:i + 2]
            jobs.append([a.bin, *args, "--csv", out, "--tag", tag])

    print(f"{len(jobs)} runs, SMs={sms}, output -> {out}")
    t0 = time.time()
    for i, cmd in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        if a.dry_run:
            continue
        r = subprocess.run(cmd)
        if r.returncode == 2:
            print("  !! validation failed in this run (see INVALID lines above)", flush=True)
        elif r.returncode != 0:
            sys.exit(f"run failed with code {r.returncode}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
