"""Figure fig_sim6_costed.pdf: Simulation 6 with costed access to structural observations.
Reads sim7b_results.json (Simulation 6 files keep the prefix sim7_).
Usage: python fig_sim6_costed.py [data_dir] [out_dir]   (defaults: code/sim6 for both)"""
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps
ps.apply(sizes=(8, 7.5, 7))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim6")
OUTD = sys.argv[2] if len(sys.argv) > 2 else DATA

R = json.load(open(os.path.join(DATA, "sim7b_results.json"))); S = R["summary"]; G = R["grid"]; P = R["params"]
COL = {k: ps.PAL[k] for k in ("FB", "TO", "RO", "BE")}
NAME = {"FB": "fixed (FB)", "TO": "tighten only (TO)", "RO": "redraw only (RO)", "BE": "full engineering (BE)"}
K = P["KAPPAS"]; KG = P["KGRID"]
xpos = {k: i for i, k in enumerate(K)}

fig = plt.figure(figsize=(6.3, 5.6))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15], hspace=0.62, wspace=0.32,
                      left=0.09, right=0.985, top=0.92, bottom=0.075)
conds = [("static", 0.0), ("static", 0.5), ("static", 1.0), ("drifting", 0.0), ("drifting", 0.5), ("drifting", 1.0)]
axs = []
for ci, (wd, p) in enumerate(conds):
    ax = fig.add_subplot(gs[ci // 3, ci % 3]); axs.append(ax)
    name = f"{wd}, p_sh={p}"
    for si, s in enumerate(["FB", "TO", "RO", "BE"]):
        m = np.array([S[f"{k}|{name}"]["strat"][s]["net"] for k in K])
        x = np.arange(len(K)) + (si - 1.5) * 0.07
        ax.plot(x, m[:, 0], color=COL[s], lw=1.3 if s == "BE" else 0.9, marker="o", ms=2.6, zorder=3 if s == "BE" else 2)
        ax.vlines(x, m[:, 1], m[:, 2], color=COL[s], lw=0.8)
    ax.set_xticks(range(len(K))); ax.set_xticklabels([f"{k:g}" for k in K])
    ax.set_title(f"{wd}, $p_{{\\mathrm{{sh}}}}={p:g}$", loc="left", fontsize=7.5)
    ax.margins(x=0.08)
    if ci % 3 == 0:
        ax.set_ylabel("net cost\n(nats/step)")
    if ci // 3 == 1:
        ax.set_xlabel("probe price $\\kappa_{\\mathrm{obs}}$", fontsize=7.5)
axs[0].text(-0.38, 1.12, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=10)
h = [Line2D([], [], color=COL[s], marker="o", ms=3, lw=1, label=NAME[s]) for s in ["FB", "TO", "RO", "BE"]]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.55, 1.0))

# (b) paired differences vs kappa (phase map kappa x drift at p_sh = 0.5)
axb = fig.add_subplot(gs[2, 0:2])
DCOL = {0.0: "#7f7f7f", 0.5: "#8e6bbf", 1.0: "#3b1f6e"}
for q in [0.0, 0.5, 1.0]:
    for key, ls in [("RO-TO", "-"), ("BE-RO", "--")]:
        m = np.array([G[f"{k},{q}"][key]["ci"] for k in KG])
        x = np.arange(len(KG)) + (0.06 if key == "BE-RO" else -0.06)
        axb.plot(x, m[:, 0], color=DCOL[q], ls=ls, lw=1.0, marker="o" if key == "RO-TO" else "s", ms=2.5)
        axb.vlines(x, m[:, 1], m[:, 2], color=DCOL[q], lw=0.7)
axb.axhline(0, color="0.6", lw=0.6)
axb.set_xticks(range(len(KG))); axb.set_xticklabels([f"{k:g}" for k in KG])
axb.set_xlabel("$\\kappa_{\\mathrm{obs}}$ (nats per probed site per window)", fontsize=7.5)
axb.set_ylabel("paired difference\n(nats/step)")
axb.set_title("Under drift, redrawing stays ahead of tightening\nat any probe price ($p_{\\mathrm{sh}}=0.5$)",
              loc="left", fontsize=7.5)
hb = [Line2D([], [], color=DCOL[q], lw=1.2, label=f"drift {q:g}") for q in [0.0, 0.5, 1.0]]
hb += [Line2D([], [], color="k", ls="-", marker="o", ms=2.5, lw=0.9, label="RO $-$ TO"),
       Line2D([], [], color="k", ls="--", marker="s", ms=2.5, lw=0.9, label="BE $-$ RO")]
axb.set_ylim(-0.56, 0.06)
axb.legend(handles=hb, loc="lower right", ncol=5, frameon=False, fontsize=7, columnspacing=0.8, handlelength=1.6, handletextpad=0.3, borderaxespad=0.1)
axb.text(-0.12, 1.2, "b", transform=axb.transAxes, fontweight="bold", fontsize=10)

# (c) probes per window
axc = fig.add_subplot(gs[2, 2])
for s in ["TO", "RO", "BE"]:
    for q, ls in [(0.0, ":"), (1.0, "-")]:
        y = [G[f"{k},{q}"]["probes"][s] for k in KG[1:]]
        axc.plot(np.arange(1, len(KG)), y, color=COL[s], ls=ls, lw=1.0, marker="o", ms=2.2)
axc.set_xticks(range(1, len(KG))); axc.set_xticklabels([f"{k:g}" for k in KG[1:]], fontsize=7.5)
axc.set_xlabel("$\\kappa_{\\mathrm{obs}}$", fontsize=7.5); axc.set_ylabel("probes per window")
axc.set_title("Probing stops above the\nbreak-even price", loc="left", fontsize=7.5)
hc = [Line2D([], [], color="k", ls="-", lw=0.9, label="drift 1"), Line2D([], [], color="k", ls=":", lw=0.9, label="static")]
hc += [Line2D([], [], color=COL[s_], lw=1.2, label=s_) for s_ in ["TO", "RO", "BE"]]
axc.legend(handles=hc, loc="upper right", frameon=False, fontsize=7, ncol=2, columnspacing=0.6, handlelength=1.4, handletextpad=0.3, borderaxespad=0.0)
axc.set_ylim(-0.08, 2.75)
axc.text(-0.36, 1.2, "c", transform=axc.transAxes, fontweight="bold", fontsize=10)
fig.savefig(os.path.join(OUTD, "fig_sim6_costed.pdf")); fig.savefig(os.path.join(OUTD, "fig_sim6_costed.png"), dpi=200)
print("saved")
