"""fig_horizon.pdf from fig_horizon_values.json (plotted values of the controlled horizon test of Theorem 5;
they agree to <= 0.001 with results/strengthening_checks.json); no simulation.
Drawn at print width (0.55 textwidth). Usage: python plot_fig_horizon.py [outdir]"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paper_style as S


def main(out="."):
    S.apply()
    V = json.load(open(os.path.join(HERE, "fig_horizon_values.json")))
    Ls = np.array([10, 20, 40, 80, 160, 320, 640, 1280.0])
    lL, lV = np.array(V["lower_bound"]).T; uL, uV = np.array(V["upper_bound"]).T; oL, oV = np.array(V["observed"]).T
    c = S.PAL["BE"]
    fig, ax = plt.subplots(figsize=(0.55 * S.TEXTWIDTH_IN, 2.25))
    lower_on_grid = np.interp(np.log(Ls), np.log(lL), lV, left=-10)
    ax.fill_between(Ls, np.maximum(lower_on_grid, -0.6), uV, color="0.9", lw=0)
    ax.plot(lL, lV, ls=(0, (3.7, 1.6)), color="0.35", lw=1.0)
    ax.plot(uL, uV, ls=(0, (1, 1.65)), color="0.35", lw=1.1)
    ax.plot(oL, oV, "-o", color=c, lw=1.5, ms=3.5, zorder=4)
    for L, a, b in V["errorbars"]: ax.plot([L, L], [a, b], color=c, lw=1.4, zorder=4)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels([str(int(v)) for v in Ls])
    ax.minorticks_off()
    ax.set_xlim(8.3, 1550); ax.set_ylim(-0.6, 0.86)
    ax.set_xlabel(r"mean regime length $\bar L$ (steps)")
    ax.set_ylabel("advantage of BE over FB\n(net cost per step)")
    ax.text(10.5, 0.67, "upper bound (converse)", fontsize=7, color="0.25", va="bottom")
    ax.text(48, -0.47, "lower bound (achievability)", fontsize=7, color="0.25", va="center")
    ax.text(10.5, -0.07, "observed", fontsize=7, color=c, va="top")
    ax.text(10.5, 0.3, "predicted\nband", fontsize=7, color="0.4", va="center")
    ax.set_title("Advantage changes sign inside the band")
    fig.savefig(os.path.join(out, "fig_horizon.pdf")); fig.savefig(os.path.join(out, "fig_horizon.png"), dpi=200)
    return fig


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
