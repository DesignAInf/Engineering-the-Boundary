"""fig_sim4_summary.pdf and fig_sim4_phase.pdf from the values logged in figure_values.json
(keys fig_sim4_summary, fig_sim4_phase; logged by make_figures.py sim4_values from results/sim4_summary.json). No simulation.
Usage: python plot_sim4_summary_phase.py [outdir]"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paper_style as S


def summary(V, out):
    AG = ["FB", "PA", "RND", "BE", "OR"]
    fig, ax = plt.subplots(1, 3, figsize=(0.9 * S.TEXTWIDTH_IN, 2.05))
    spec = [("net", "net payoff per step", "Most payoff after OR"),
            ("surprisal", "inferential surprisal (nats)", "Least surprise after OR"),
            ("viab", "fraction of time viable", "BE nearly always viable")]
    for i, (m, ylab, ttl) in enumerate(spec):
        mu = [V[a][m][0] for a in AG]; ci = [V[a][m][1] for a in AG]
        ax[i].bar(range(len(AG)), mu, yerr=ci, color=[S.PAL[a] for a in AG], width=0.72, capsize=2,
                  error_kw=dict(lw=0.9))
        ax[i].set_xticks(range(len(AG))); ax[i].set_xticklabels(AG)
        ax[i].set_ylabel(ylab); ax[i].set_title(ttl)
    for a, s in zip(ax, "abc"): S.letter(a, s, dx=-0.34, dy=1.03)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(out, "fig_sim4_summary.pdf")); fig.savefig(os.path.join(out, "fig_sim4_summary.png"), dpi=200)
    return fig


# Cells whose stored (3-decimal) value ends in 5 cannot be rounded to 2 decimals from the stored value alone;
# their labels are the 2-decimal roundings of the unrounded values in results/sim4_summary.json. Key: (array, kappa row, L column).
TIE_LABELS = {("advPA", 0, 0): "0.13", ("advPA", 0, 2): "0.22", ("advPA", 0, 6): "-0.01", ("advPA", 3, 5): "0.06",
              ("advFB", 2, 0): "-0.15", ("advFB", 2, 3): "0.23", ("advFB", 3, 1): "-0.20"}


def fmt2(v):
    """2-decimal label with round-half-away-from-zero: the stored values carry 3 decimals, and this reproduces
    the 2-decimal roundings of the unrounded values in results/sim4_summary.json."""
    from decimal import Decimal, ROUND_HALF_UP
    t = str(Decimal(repr(float(v))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return "0.00" if t in ("-0.00", "0.00") else t


def phase(V, out):
    Ls, kaps = V["Ls"], V["kaps"]
    fig, ax = plt.subplots(1, 2, figsize=(S.TEXTWIDTH_IN, 2.75))
    for a_, key, ttl, lab in [(ax[0], "advPA", "Gain over PA needs change and cheap moves", "BE − PA"),
                              (ax[1], "advFB", "Gain over FB except static or short-and-costly", "BE − FB")]:
        A_ = np.array(V[key]); lim = np.abs(A_).max()
        im = a_.imshow(A_, cmap="RdBu", norm=TwoSlopeNorm(0.0, -lim, lim), origin="lower", aspect="auto")
        a_.set_xticks(range(len(Ls))); a_.set_xticklabels(["∞" if L == "inf" else str(int(float(L))) for L in Ls])
        a_.set_yticks(range(len(kaps))); a_.set_yticklabels([int(k) for k in kaps])
        a_.set_xlabel(r"mean regime duration $L$ (steps)"); a_.set_ylabel(r"re-wiring cost $\kappa$")
        a_.tick_params(length=0)
        for s in a_.spines.values(): s.set_visible(False)
        for i in range(len(kaps)):
            for j in range(len(Ls)):
                v = A_[i, j]
                a_.text(j, i, TIE_LABELS.get((key, i, j), fmt2(v)), ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * lim else "black")
        cb = plt.colorbar(im, ax=a_, fraction=0.05, pad=0.03); cb.outline.set_visible(False)
        cb.set_label(lab + " (net payoff per step)")
        a_.set_title(ttl)
    for a, s in zip(ax, "ab"): S.letter(a, s, dx=-0.2, dy=1.03)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(out, "fig_sim4_phase.pdf")); fig.savefig(os.path.join(out, "fig_sim4_phase.png"), dpi=200)
    return fig


def main(out="."):
    S.apply()
    FV = json.load(open(os.path.join(HERE, "figure_values.json")))
    return summary(FV["fig_sim4_summary"], out), phase(FV["fig_sim4_phase"], out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
