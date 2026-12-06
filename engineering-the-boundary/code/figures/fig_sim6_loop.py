"""Figure fig_sim6_loop.pdf: Simulation 6, closed detection-inversion-verification loop.
Reads sim7_results.json, sim7_runs.csv and sim7_timeline.json (Simulation 6 files keep the prefix sim7_).
Usage: python fig_sim6_loop.py [data_dir] [out_dir]   (defaults: code/sim6 for both)"""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps
ps.apply(sizes=(8, 7.5, 7))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim6")
OUTD = sys.argv[2] if len(sys.argv) > 2 else DATA

R = json.load(open(os.path.join(DATA, "sim7_results.json"))); runs = pd.read_csv(os.path.join(DATA, "sim7_runs.csv"))
TL = json.load(open(os.path.join(DATA, "sim7_timeline.json")))
P = R["params"]
COL = {k: ps.PAL[k] for k in ("FB", "TO", "RO", "BE")}
NAME = {"FB": "fixed (FB)", "TO": "tighten only (TO)", "RO": "redraw only (RO)", "BE": "full engineering (BE)"}
STR = ["FB", "TO", "RO", "BE"]

fig = plt.figure(figsize=(6.3, 5.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.1], height_ratios=[1, 0.95], hspace=0.48, wspace=0.6,
                      left=0.095, right=0.975, top=0.93, bottom=0.16)
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, :])

# ---- (a) net cost by strategy and condition ----
conds = list(R["summary"].keys())
xt = []; xl = []
for ci, c in enumerate(conds):
    x0 = ci + (0.45 if ci >= 3 else 0.0)
    s = R["summary"][c]
    for si, k in enumerate(STR):
        m, lo, hi = s["strat"][k]["mean"]
        x = x0 + (si - 1.5) * 0.17
        vals = runs[(runs.condition == c) & (runs.strategy == k)].net.values
        jit = np.random.default_rng(ci * 10 + si).uniform(-0.035, 0.035, len(vals))
        axa.scatter(x + jit, vals, s=2, color=COL[k], alpha=0.25, lw=0, zorder=1)
        axa.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=3.6, color=COL[k], mec="white",
                     mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
    o = s["oracle"][0]
    axa.plot([x0 - 0.36, x0 + 0.36], [o, o], ls=":", color="k", lw=0.8, zorder=2)
    xt.append(x0); xl.append(f"{s['p_sh']:g}")
axa.set_xticks(xt); axa.set_xticklabels(xl)
axa.set_xlabel("probability that a leak is shieldable, $p_{\\mathrm{sh}}$")
axa.set_ylabel("net cost (nats per step)")
axa.axhline(0, color="0.8", lw=0.5, zorder=0)
yl = axa.get_ylim(); axa.set_ylim(yl[0], yl[1] + 0.1)
axa.text(1.0, 0.985, "static pair", ha="center", va="top", fontsize=7.5, transform=axa.get_xaxis_transform())
axa.text(4.45, 0.985, "drifting pair", ha="center", va="top", fontsize=7.5, transform=axa.get_xaxis_transform())
axa.axvline(2.72, color="0.7", lw=0.6)
axa.set_title("Each operation wins where the other fails", loc="left", fontsize=8)
h = [Line2D([], [], marker="o", ls="", color=COL[k], ms=3.5, label=NAME[k]) for k in STR]
h.append(Line2D([], [], ls=":", color="k", lw=0.8, label="per-regime optimum"))
axa.legend(handles=h, loc="upper left", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2,
           bbox_to_anchor=(0.0, 0.92), ncol=1)
axa.text(-0.07, 1.06, "a", transform=axa.transAxes, fontweight="bold", fontsize=10, va="bottom")

# ---- (b) phase diagram ----
gq = [0.0, 0.25, 0.5, 0.75, 1.0]; gp = [0.0, 0.25, 0.5, 0.75, 1.0]
Z = np.zeros((5, 5)); best = np.zeros((5, 5), bool); sig = np.zeros((5, 5), bool)
for i, q in enumerate(gq):
    for j, p in enumerate(gp):
        g = R["grid"][f"{q},{p}"]
        Z[i, j] = g["RO_TO"][0]; sig[i, j] = g["p_RO_TO"] < 0.05
        best[i, j] = (g["BE_TO"][2] < 0 and g["BE_RO"][2] < 0)
vm = np.abs(Z).max()
im = axb.imshow(Z, origin="lower", cmap="PuOr_r", vmin=-vm, vmax=vm, aspect="auto")
for i in range(5):
    for j in range(5):
        txt = f"{Z[i, j]:+.2f}".replace("-", "−") + ("" if sig[i, j] else "$^{\\mathrm{ns}}$")
        axb.text(j, i + (0.14 if best[i, j] else 0), txt, ha="center", va="center", fontsize=6.4,
                 color="white" if abs(Z[i, j]) > 0.6 * vm else "k")
        if best[i, j]:
            axb.plot(j, i - 0.25, marker="*", ms=5, color="white" if abs(Z[i, j]) > 0.6 * vm else "k", mew=0)
axb.set_xticks(range(5)); axb.set_xticklabels([f"{p:g}" for p in gp])
axb.set_yticks(range(5)); axb.set_yticklabels([f"{q:g}" for q in gq])
axb.set_xlabel("$p_{\\mathrm{sh}}$"); axb.set_ylabel("drift probability per regime")
cb = fig.colorbar(im, ax=axb, fraction=0.06, pad=0.03)
cb.set_label("RO $-$ TO (nats/step)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
axb.set_title("Redrawing beats tightening except\nin static, shieldable worlds", loc="left", fontsize=8)
axb.text(-0.34, 1.06, "b", transform=axb.transAxes, fontweight="bold", fontsize=10, va="bottom")

# ---- (c) representative run ----
W = P["W"]; L = P["L"]; tmax = 3000; nw = tmax // W
regs = TL["regs"]
for r, (pair, leak, sh) in enumerate(regs):
    if r * L >= tmax:
        break
    if not sh:
        axc.axvspan(r * L, min((r + 1) * L, tmax), color="0.92", lw=0, zorder=0)
    axc.axvline(r * L, color="0.75", lw=0.5, zorder=0)
for k, lw, a in [("TO", 0.8, 0.9), ("RO", 0.8, 0.9), ("BE", 1.4, 1.0)]:
    tl = TL["agents"][k]["timeline"][:nw]
    t = np.array([e["w"] * W for e in tl]); c = np.array([e["cost"] for e in tl])
    axc.step(np.r_[t, tmax], np.r_[c, c[-1]], where="post", color=COL[k], lw=lw, alpha=a, zorder=2 if k != "BE" else 3)
tl = TL["agents"]["BE"]["timeline"][:nw]
ytop = 0.62
for e in tl:
    t = (e["w"] + 1) * W
    if "move" in e:
        mv = e["move"]
        if mv["shield_try"]:
            axc.plot(t, ytop, marker="v", color="#cc79a7", ms=4, mew=0, zorder=4)
        if mv["ports"] > 0:
            mk = "D" if e.get("fallback") else "|"
            axc.plot(t, ytop - 0.11, marker=mk, color="#009e73", ms=4 if mk == "D" else 6, mew=1.0, zorder=4)
    if "verify" in e:
        v = e["verify"]
        axc.plot(e["w"] * W + W / 2, ytop + 0.11, marker="o" if v["verified"] else "x",
                 color="k", ms=3 if v["verified"] else 3.5, mew=0.9,
                 mfc="k" if v["verified"] else "none", zorder=4)
axc.set_xlim(0, tmax); axc.set_ylim(-0.75, 0.8)
axc.set_xlabel("time step"); axc.set_ylabel("true cost per step\n$G-I(\\eta;B)$ (nats)")
axc.set_title(f"One drifting run ($p_{{\\mathrm{{sh}}}}=0.5$): detect, invert, verify, fall back", loc="left", fontsize=8)
h = [Line2D([], [], color=COL["BE"], lw=1.4, label="BE"), Line2D([], [], color=COL["RO"], lw=0.8, label="RO"),
     Line2D([], [], color=COL["TO"], lw=0.8, label="TO"),
     Line2D([], [], marker="v", ls="", color="#cc79a7", ms=4, label="shield placed"),
     Line2D([], [], marker="|", ls="", color="#009e73", ms=6, mew=1.0, label="ports moved"),
     Line2D([], [], marker="D", ls="", color="#009e73", ms=3.5, label="fallback: leak recruited"),
     Line2D([], [], marker="o", ls="", color="k", ms=3, label="verified"),
     Line2D([], [], marker="x", ls="", color="k", ms=3.5, mew=0.9, label="verification failed"),
     Patch(color="0.92", label="unshieldable regime")]
axc.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=7, columnspacing=1.0,
           handletextpad=0.3, bbox_to_anchor=(0.5, -0.24))
axc.set_yticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
axc.text(-0.05, 1.06, "c", transform=axc.transAxes, fontweight="bold", fontsize=10, va="bottom")

fig.savefig(os.path.join(OUTD, "fig_sim6_loop.pdf")); fig.savefig(os.path.join(OUTD, "fig_sim6_loop.png"), dpi=200)
print("saved")
