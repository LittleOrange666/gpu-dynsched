#!/usr/bin/env python3
"""Paper figures at print size (single column 3.33 in, double 7 in, text >= 8 pt).

    python scripts/make_figs.py   (run from the repository root)

Reads the sweep CSVs in results/ and writes the paper's figures to figures/.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plot import COLORS, VARIANT_ORDER, best_g, load, plain_log  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
COL, FULL = 3.33, 7.0

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.markersize": 3, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "axes.titlepad": 3, "legend.handlelength": 1.8, "legend.borderpad": 0.3,
    "legend.labelspacing": 0.25,
})
GPU_STYLE = {"RTX 5070 Ti": "-", "RTX 4090": "--", "RTX 3090": ":", "H100": "-."}
GPU_SHORT = {"RTX 5070 Ti": "5070 Ti", "RTX 4090": "4090", "RTX 3090": "3090", "H100": "H100"}
TT = {v: v.replace("_", r"\_") for v in VARIANT_ORDER}


def save(fig, name, pad=0.01):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("wrote", name)


def skew(d4):
    e = d4[(d4["exp"] == "E2") & (d4["order"] == "natural") & (d4["workload"] == "powerlaw")]
    panels = [("RTX 5070 Ti", "asc", "ratio", "(a) 5070 Ti, heavy rows at the end"),
              ("RTX 5070 Ti", "asc", "idle_frac", "(b) 5070 Ti, heavy rows at the end"),
              ("RTX 4090", "random", "ratio", "(c) 4090, rows shuffled")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
    for ax, (dev, layout, what, title) in zip(axes, panels):
        g = e[(e["device"] == dev) & (e["layout"] == layout) & (e["K"] == 1024)].copy()
        g["ratio"] = g["ms_median"] / g.groupby("len_cv")["ms_median"].transform("min")
        for v in VARIANT_ORDER:
            gv = g[g["variant"] == v].sort_values("len_cv")
            if not gv.empty:
                ax.plot(gv["len_cv"], gv[what], marker="o", color=COLORS[v], label=v)
        ax.set_xscale("log")
        plain_log(ax, "x")
        ax.set_xlabel("row-length CV")
        ax.set_title(title)
        if what == "ratio":
            ax.axhline(1, color="k", lw=0.5)
            ax.set_ylabel("time / best")
            if g["ratio"].max() > 3:
                ax.set_yscale("log")
                plain_log(ax, "y")
        else:
            ax.set_ylabel("SM idle fraction")
            ax.set_ylim(-0.02, 1.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), frameon=False,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "skew")


def granularity(d1):
    e = d1[(d1["exp"] == "E3") & (d1["alpha"] == 2)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.9), sharey=True)
    for ax, K in zip(axes, [0, 256]):
        g = e[e["K"] == K]
        for dev, ls in GPU_STYLE.items():
            for v in ["dyn", "dyn_hier", "dyn_guided"]:
                gv = g[(g["device"] == dev) & (g["variant"] == v)].sort_values("G")
                if gv.empty:
                    continue
                ax.plot(gv["G"], gv["ms_median"] / gv["ms_median"].min(), marker="o", ls=ls,
                        color=COLORS[v])
        ax.set_xscale("log", base=2)
        Gs = sorted(int(x) for x in g["G"].unique())
        ax.set_xticks(Gs, [str(x) for x in Gs])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("G (rows per grab)")
        ax.set_title(f"({'ab'[K > 0]}) 1M rows, $\\alpha$=2, K={K}")
    axes[0].set_ylabel("time / best G")
    h = [plt.Line2D([], [], color=COLORS[v], marker="o") for v in ["dyn", "dyn_hier", "dyn_guided"]]
    h += [plt.Line2D([], [], color="k", ls=ls) for ls in GPU_STYLE.values()]
    l = ["dyn", "dyn_hier", "dyn_guided"] + [GPU_SHORT[k] for k in GPU_STYLE]
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(w_pad=0.8)
    save(fig, "granularity")


def scaling(d1):
    e = best_g(d1[(d1["exp"] == "E4") & ~d1["weak"] & (d1["alpha"] == 2) & (d1["K"] == 0)])
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9))
    for ax, dev in zip(axes, ["RTX 4090", "H100"]):
        g = e[e["device"] == dev]
        for v in ["static_cyclic", "dyn", "dyn_hier"]:
            gv = g[g["variant"] == v].sort_values("sms_used")
            ax.plot(gv["sms_used"], 1.0 / gv["ms_median"], marker="o", color=COLORS[v], label=v)
        sms = sorted(int(x) for x in g["sms_used"].unique())
        ticks = [s for s in sms if s in (0, 32, 64) or s == sms[-1]]
        ax.set_xticks(ticks, [str(s) for s in ticks])
        ax.set_xlim(0, sms[-1] * 1.05)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("SMs used")
        ax.set_title(GPU_SHORT[dev])
    axes[0].set_ylabel("throughput (1/ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), frameon=False,
               columnspacing=0.8, handlelength=1.4)
    fig.tight_layout(w_pad=0.3)
    save(fig, "scaling")


def lpt(d4):
    e = d4[(d4["exp"] == "E5") & (d4["device"] == "RTX 4090") & (d4["layout"] == "random") & (d4["K"] == 1024)]
    rows = []
    for (v, G), g in e.groupby(["variant", "G"]):
        nat = g[g["order"] == "natural"]["ms_median"]
        srt = g[g["order"] == "sorted"]
        if nat.empty or srt.empty:
            continue
        gain = nat.iloc[0] - srt["ms_median"].iloc[0]
        rows.append((VARIANT_ORDER.index(v), G, v + (f" G={int(G)}" if G > 0 else ""),
                     srt["ms_median"].iloc[0] / nat.iloc[0],
                     srt["prep_ms"].iloc[0] / gain if gain > 0 else np.inf, v))
    rows.sort()
    fig, ax = plt.subplots(figsize=(FULL, 1.75))
    x = np.arange(len(rows))
    bars = ax.bar(x, [r[3] for r in rows], 0.7, color=[COLORS[r[5]] for r in rows])
    for b, r in zip(bars, rows):
        if np.isfinite(r[4]):
            ax.annotate(f"{r[4]:.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                        va="bottom", xytext=(0, 1), textcoords="offset points", fontsize=8)
    ax.axhline(1, color="k", lw=0.6)
    ax.set_yscale("log")
    plain_log(ax)
    ax.set_xticks(x, [r[2] for r in rows], rotation=35, ha="right")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.8)
    ax.set_ylabel("sorted / natural")
    fig.tight_layout()
    save(fig, "lpt", pad=0.05)


def maxdeg(d4):
    e = best_g(d4[(d4["exp"] == "E6") & (d4["device"] == "RTX 4090") & (d4["K"] == 1024)])
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    for v in VARIANT_ORDER:
        gv = e[e["variant"] == v].sort_values("len_max")
        if not gv.empty:
            ax.plot(gv["len_max"], gv["ms_median"], marker="o", color=COLORS[v], label=v)
    ax.set_xscale("log", base=2)
    ms = sorted(int(x) for x in e["len_max"].unique())
    ax.set_xticks(ms, [f"{x // 1024}K" for x in ms])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("longest row (nnz)")
    ax.set_ylabel("time (ms)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False, handlelength=1.4)
    fig.tight_layout()
    save(fig, "maxdeg")


def main():
    d4 = load([os.path.join(RES, f) for f in ["5070ti_full.csv", "4090_full.csv", "3090_full.csv"]])
    d1 = load([os.path.join(RES, f) for f in ["5070ti_full1m.csv", "4090_full1m.csv", "3090_full1m.csv",
                                              "h100_full1m.csv"]])
    d1["device"] = d1["device"].replace({"NVIDIA H100 80GB HBM3": "H100"})
    skew(d4)
    granularity(d1)
    scaling(d1)
    lpt(d4)
    maxdeg(d4)


if __name__ == "__main__":
    main()
