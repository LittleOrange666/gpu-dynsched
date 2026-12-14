#!/usr/bin/env python3
"""Turn sweep CSVs into figures + summary tables.

    python scripts/plot.py results/5070ti_full.csv results/h100_full.csv --out results/figs

Several CSVs (e.g. one per GPU) are overlaid; GPUs are told apart by the `device` column.
Speedups versus CPU use the CPU rows from the same CSV (i.e. the host of that GPU).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

VARIANT_ORDER = ["hw", "static_block", "static_cyclic", "dyn", "dyn_hier", "dyn_guided", "dyn_nnz", "cusparse"]
# One fixed color per variant across every figure; GPUs are told apart by line style.
COLORS = {v: f"C{i}" for i, v in enumerate(VARIANT_ORDER)}
DEV_STYLE = ["-", "--", ":", "-."]


def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        d["source"] = os.path.basename(p)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["device"] = d["device"].astype(str).str.replace("NVIDIA GeForce ", "", regex=False)  # short legends/filenames
    d["exp"] = d["tag"].fillna("").astype(str).str.split(":").str[1].fillna("")
    d["weak"] = d["tag"].fillna("").astype(str).str.endswith(":weak")
    bad = d[(d["valid"] == 0)]
    if len(bad):
        print(f"WARNING: {len(bad)} invalid rows (wrong results) excluded:")
        print(bad[["device", "variant", "G", "sms_req", "K", "order", "max_rel_err"]].to_string())
    return d[d["valid"] == 1].copy()


def gpus(d):
    return [g for g in d["device"].unique() if g != "CPU"]


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".png"), dpi=150)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def best_g(df):
    """For variants with a G sweep keep the best G per configuration."""
    keys = ["source", "device", "workload", "rows", "weak", "alpha", "layout", "len_cv", "len_max", "K", "order", "variant", "sms_req"]
    return df.loc[df.groupby(keys)["ms_median"].idxmin()]


def fig_speedup(d, out):
    e = d[(d["exp"] == "E1") & (d["sms_req"].astype(str).isin(["all", "nan"]) | d["device"].eq("CPU"))]
    if e.empty:
        return
    gpu_of = {src: (g[g["device"] != "CPU"]["device"].iloc[0] if (g["device"] != "CPU").any() else src)
              for src, g in d.groupby("source")}
    rows = []
    for (src, wl, K), g in e.groupby(["source", "workload", "K"]):
        seq = g[g["variant"] == "cpu_seq"]["ms_median"]
        if seq.empty:
            continue
        seq = seq.iloc[0]
        nat = g[(g["order"] == "natural")]
        for v, gv in nat.groupby("variant"):
            rows.append(dict(source=src, device=gpu_of[src], workload=wl, K=K, variant=v,
                             speedup=seq / gv["ms_median"].min()))
    s = pd.DataFrame(rows)
    if s.empty:
        return
    s.to_csv(os.path.join(out, "table_speedup_vs_cpu_seq.csv"), index=False)
    for (wl, K), g in s.groupby(["workload", "K"]):
        fig, ax = plt.subplots(figsize=(8, 4))
        piv = g.pivot_table(index="variant", columns="device", values="speedup")
        order = [v for v in ["cpu_omp_static", "cpu_omp_dynamic", *VARIANT_ORDER] if v in piv.index]
        piv = piv.loc[order]
        piv.plot.bar(ax=ax, logy=True, legend=False, rot=30)
        if len(piv.columns) > 1:  # several GPUs: legend outside so it never covers a bar
            ax.legend(title="GPU (CPU rows: its host)", loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.0f", fontsize=7, padding=1)
        ax.set_xticklabels(ax.get_xticklabels(), ha="right")
        ax.set_xlabel("")
        ax.set_ylim(top=ax.get_ylim()[1] * 3)
        ax.set_ylabel("speedup vs. CPU sequential (log)")
        ax.set_title(f"E1 speedup — {wl}, K={K}")
        save(fig, out, f"E1_speedup_{wl}_K{K}")


def fig_skew(d, out):
    e = d[(d["exp"] == "E2") & (d["device"] != "CPU") & (d["order"] == "natural")]
    if e.empty:
        return
    # powerlaw (alpha sweep) = solid lines; bimodal (heavy-fraction sweep) = dashed, square markers
    style = {"powerlaw": ("o", "-"), "bimodal": ("s", "--")}
    for (dev, layout, K), g in e.groupby(["device", "layout", "K"]):
        g = g.copy()
        g["ratio"] = g["ms_median"] / g.groupby(["workload", "len_cv"])["ms_median"].transform("min")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for v in VARIANT_ORDER:
            for wl, (mk, ls) in style.items():
                gv = g[(g["variant"] == v) & (g["workload"] == wl)].sort_values("len_cv")
                if gv.empty:
                    continue
                kw = dict(color=COLORS[v], marker=mk, ls=ls, label=v if wl == "powerlaw" else None)
                axes[0].plot(gv["len_cv"], gv["ratio"], **kw)
                axes[1].plot(gv["len_cv"], gv["idle_frac"], **kw)
        if g["ratio"].max() > 3:  # log only when the spread needs it
            axes[0].set_yscale("log")
            plain_log(axes[0], "y")
        axes[0].axhline(1, color="k", lw=0.6)
        axes[0].set_ylabel("time / best for that workload")
        axes[1].set_ylabel("SM idle fraction")
        axes[1].set_ylim(-0.02, 1.02)
        for ax in axes:
            ax.set_xscale("log")
            plain_log(ax, "x")
            ax.set_xlabel("row-length CV (skew)")
        h, l = axes[0].get_legend_handles_labels()
        if (g["workload"] == "bimodal").any():
            h += [plt.Line2D([], [], color="k", marker="o", ls="-"), plt.Line2D([], [], color="k", marker="s", ls="--")]
            l += ["power-law (α sweep)", "bimodal (heavy-fraction sweep)"]
        axes[1].legend(h, l, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        fig.suptitle(f"E2 skew sweep — {dev}, layout={layout}, K={K}")
        save(fig, out, f"E2_skew_{safe(dev)}_{layout}_K{K}")


def fig_granularity(d, out):
    e = d[(d["exp"] == "E3") & (d["device"] != "CPU")]
    if e.empty:
        return
    for (alpha, K), g in e.groupby(["alpha", "K"]):
        fig, ax = plt.subplots(figsize=(7, 4))
        devs = g["device"].unique()
        for i, dev in enumerate(devs):
            for v in [v for v in VARIANT_ORDER if v in set(g["variant"])]:
                gv = g[(g["device"] == dev) & (g["variant"] == v)].sort_values("G")
                norm = gv["ms_median"] / gv["ms_median"].min()
                ax.plot(gv["G"], norm, marker="o", ls=DEV_STYLE[i % 4], color=COLORS[v], label=label(dev, v, devs))
        ax.set_xscale("log", base=2)
        Gs = sorted(int(x) for x in g["G"].unique())
        ax.set_xticks(Gs, [str(x) for x in Gs])
        ax.set_xlabel("G (rows per grab)"); ax.set_ylabel("time / best G (same GPU & variant)")
        ax.set_title(f"E3 granularity — alpha={alpha}, K={K}")
        if len(devs) > 1:  # many lines: legend outside so it never covers a curve
            fig.set_size_inches(10, 4)
            ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        else:
            ax.legend(fontsize=8)
        save(fig, out, f"E3_granularity_a{alpha}_K{K}")
    t = (e.loc[e.groupby(["device", "variant", "alpha", "K"])["ms_median"].idxmin()]
         [["device", "variant", "alpha", "K", "G", "ms_median"]])
    t.to_csv(os.path.join(out, "table_best_G.csv"), index=False)
    print(t.to_string(index=False))


def fig_scaling(d, out):
    e = best_g(d[(d["exp"] == "E4") & (d["device"] != "CPU")])
    if e.empty:
        return
    strong, weak = e[~e["weak"]], e[e["weak"]]
    for (dev, alpha, K), g in strong.groupby(["device", "alpha", "K"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for v in [v for v in VARIANT_ORDER if v in set(g["variant"])]:
            gv = g[g["variant"] == v].sort_values("sms_used")
            t1 = gv[gv["sms_used"] == gv["sms_used"].min()]["ms_median"].iloc[0]
            ax.plot(gv["sms_used"], t1 / gv["ms_median"] * gv["sms_used"].min(), "o-", color=COLORS[v], label=v)
        m = g["sms_used"].max()
        ax.plot([1, m], [1, m], "k--", lw=0.8, label="ideal")
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
        sm_ticks(ax, g["sms_used"])
        p2 = [2 ** i for i in range(int(np.log2(m)) + 1)]
        ax.set_yticks(p2, [str(v) for v in p2])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("SMs used"); ax.set_ylabel("speedup vs. 1 SM")
        ax.set_title(f"E4 strong scaling — {dev}, alpha={alpha}, K={K}")
        ax.legend(fontsize=8)
        save(fig, out, f"E4_strong_{safe(dev)}_a{alpha}_K{K}")
    for (dev, K), g in weak.groupby(["device", "K"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for v in [v for v in VARIANT_ORDER if v in set(g["variant"])]:
            gv = g[g["variant"] == v].sort_values("sms_used")
            ax.plot(gv["sms_used"], gv["ms_median"].iloc[0] / gv["ms_median"], "o-", color=COLORS[v], label=v)
        ax.axhline(1, color="k", ls="--", lw=0.8)
        ax.set_xscale("log", base=2); ax.set_ylim(0, 1.2)
        sm_ticks(ax, g["sms_used"])
        ax.set_xlabel("SMs used (work ∝ SMs)"); ax.set_ylabel("weak-scaling efficiency")
        ax.set_title(f"E4 weak scaling — {dev}, K={K}")
        ax.legend(fontsize=8)
        save(fig, out, f"E4_weak_{safe(dev)}_K{K}")


def fig_lpt(d, out):
    """natural vs. longest-first; sorted = physically reordered CSR, sorted_idx = via permutation."""
    e = d[(d["exp"] == "E5") & (d["device"] != "CPU")]
    if e.empty:
        return
    rows = []
    keys = ["device", "layout", "K", "variant", "G"]
    for k, g in e.groupby(keys):
        nat = g[g["order"] == "natural"]["ms_median"]
        if nat.empty:
            continue
        for order in ["sorted", "sorted_idx"]:
            srt = g[g["order"] == order]
            if srt.empty:
                continue
            gain = nat.iloc[0] - srt["ms_median"].iloc[0]
            prep = srt["prep_ms"].iloc[0]
            rows.append(dict(zip(keys, k), order=order, natural_ms=nat.iloc[0], sorted_ms=srt["ms_median"].iloc[0],
                             prep_ms=prep, break_even_iters=(prep / gain) if gain > 0 else np.inf))
    t = pd.DataFrame(rows)
    if t.empty:
        return
    t.to_csv(os.path.join(out, "table_lpt_break_even.csv"), index=False)
    print(t.to_string(index=False))
    for (dev, layout, K), g in t.groupby(["device", "layout", "K"]):
        g = g.copy()
        g["ratio"] = g["sorted_ms"] / g["natural_ms"]
        g["key"] = g["variant"] + np.where(g["G"] > 0, " G=" + g["G"].astype(int).astype(str), "")
        g["vi"] = g["variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)})
        keys = g.sort_values(["vi", "G"])["key"].drop_duplicates().tolist()
        orders = [o for o in ["sorted", "sorted_idx"] if o in set(g["order"])]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        x = np.arange(len(keys))
        w = 0.8 / len(orders)
        for j, o in enumerate(orders):
            go = g[g["order"] == o].set_index("key").reindex(keys)
            bars = ax.bar(x + (j - (len(orders) - 1) / 2) * w, go["ratio"], w, label=o)
            # break-even iterations (sort cost / per-iteration gain) above bars that pay off
            for b, be in zip(bars, go["break_even_iters"]):
                if np.isfinite(be):
                    ax.annotate(f"{be:.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                                ha="center", va="top", fontsize=7, xytext=(0, -2), textcoords="offset points")
        ax.axhline(1, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(x, keys, rotation=30, ha="right")
        ax.set_ylabel("time sorted / natural (log)")
        plain_log(ax)
        ax.set_title(f"E5 longest-first — {dev}, layout={layout}, K={K}  (labels: break-even iterations)")
        ax.legend(fontsize=8)
        save(fig, out, f"E5_lpt_{safe(dev)}_{layout}_K{K}")


def fig_maxdeg(d, out):
    e = best_g(d[(d["exp"] == "E6") & (d["device"] != "CPU")])
    if e.empty:
        return
    for (dev, K), g in e.groupby(["device", "K"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for v in [v for v in VARIANT_ORDER if v in set(g["variant"])]:
            gv = g[g["variant"] == v].sort_values("len_max")
            ax.plot(gv["len_max"], gv["ms_median"], "o-", color=COLORS[v], label=v)
        ax.set_xscale("log", base=2); ax.set_xlabel("largest task (row nnz)"); ax.set_ylabel("ms")
        ms = sorted(int(x) for x in g["len_max"].unique())
        ax.set_xticks(ms, [f"{x // 1024}K" if x % 1024 == 0 else str(x) for x in ms])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"E6 task-size ceiling — {dev}, K={K}")
        ax.legend(fontsize=8)
        save(fig, out, f"E6_maxdeg_{safe(dev)}_K{K}")


def label(dev, v, devs):
    """Line label: just the variant when only one GPU is plotted."""
    return v if len(devs) <= 1 else f"{dev} · {v}"


def sm_ticks(ax, sms):
    """Mark the measured SM counts on a log2 axis; the largest one is "all"."""
    sms = sorted(int(x) for x in set(sms))
    top = sms[-1]
    sms = [x for x in sms if x == top or x < top / 1.3]  # drop ticks that would collide with "all"
    ax.set_xticks(sms, [f"{x}\n(all)" if x == top else str(x) for x in sms])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def plain_log(ax, which="y"):
    """Plain numbers (1, 2, 5, 10, ...) instead of 10^k on a log axis."""
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))


def safe(s):
    return "".join(c if c.isalnum() else "_" for c in str(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="results/figs")
    a = ap.parse_args()
    d = load(a.csv)
    os.makedirs(a.out, exist_ok=True)
    print("GPUs:", ", ".join(gpus(d)))
    for f in (fig_speedup, fig_skew, fig_granularity, fig_scaling, fig_lpt, fig_maxdeg):
        f(d, a.out)


if __name__ == "__main__":
    main()
