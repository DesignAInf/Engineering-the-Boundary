"""Figure fig_dichotomy_nongaussian.pdf, drawn from the stored results (no simulation).

(a) outcome counts per functional and system class: dichotomy_summary.json (written by an_dichotomy.py);
(b) per-system changes of the leak G and of h(X|B,Y), Ising, descent on G with homeostat (G_reg) and on
    h(X|B) without homeostat (hXB_free): dichotomy_ising_results.json;
(c) h(X|B) at the exact blanket against its limit on the best fusion ray (t = 40): fusion_ray_check.json.
Usage: python dichotomy_figure.py [outdir]   (run from code/nongaussian)
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figures"))
import paper_style as S


def main(out="."):
    S.apply()
    D = json.load(open(os.path.join(HERE, "dichotomy_summary.json")))
    M = json.load(open(os.path.join(HERE, "dichotomy_ising_results.json")))
    F = json.load(open(os.path.join(HERE, "fusion_ray_check.json")))
    OC = {"thing": "#1f4e9c", "leak": "#bdbdbd", "isolation": "#e69f00", "fusion": "#7b3294"}
    cols = ["Gaussian 2+2+2", "Ising 2+2+2", "Ising 3+2+3", "Langevin (W)", "Langevin (W,V)"]
    chead = ["Gauss.\n2+2+2", "Ising\n2+2+2", "Ising\n3+2+3", "Lang.\n$W$", "Lang.\n$W,V$"]
    rows = [("G_reg", "leak $G$", True), ("G_free", "leak $G$", False), ("D_reg", "exclusive gap $\\Delta$", True),
            ("HD_free", "$h(B)+\\Delta$", False), ("hXB_free", "surprise $h(X|B)$", False),
            ("hXB_reg", "surprise $h(X|B)$", True), ("H_free", "joint $h(Y,B,X)$", False), ("H_reg", "joint $h(Y,B,X)$", True)]
    equiv = {"D_reg": "G_reg", "HD_free": "H_free", "hXB_reg": "G_reg"}   # Gaussian identities (caption)

    fig = plt.figure(figsize=(0.92 * S.TEXTWIDTH_IN - 0.1, 3.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1.0], height_ratios=[1, 1], wspace=0.30, hspace=0.75,
                          left=0.01, right=0.985, top=0.86, bottom=0.13)
    # (a) outcome table: bar = fractions of outcomes, number = exact blankets (things)
    ax = fig.add_subplot(gs[:, 0]); XL = -2.35
    ax.set_xlim(XL, len(cols) + 0.75); ax.set_ylim(len(rows) + 0.05, -1.45); ax.axis("off")
    cw, rh = 0.92, 0.70
    for i, (key, name, hom) in enumerate(rows):
        for j, c in enumerate(cols):
            k = f"{c} | {key}"; eq = k not in D
            rec = D[f"{c} | {equiv[key]}"] if eq else D[k]; n = rec["n"]; x0 = j + 0.04
            for o in ("thing", "leak", "isolation", "fusion"):
                w = cw * rec["counts"].get(o, 0) / n
                if w > 0:
                    ax.add_patch(Rectangle((x0, i - rh / 2), w, rh, fc=OC[o], ec="none", alpha=0.4 if eq else 1))
                    x0 += w
            ax.text(j + 0.04 + cw / 2, i, ("≡" if eq else "") + f"{rec['counts'].get('thing', 0)}", ha="center",
                    va="center", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8))
        ax.text(-0.08, i, name, ha="right", va="center", fontsize=7)
        ax.text(len(cols) + 0.38, i, "yes" if hom else "no", ha="center", va="center", fontsize=7,
                color="k" if hom else "#777777")
    for j, (h, c) in enumerate(zip(chead, cols)):
        ax.text(j + 0.04 + cw / 2, -0.45, h, ha="center", va="bottom", fontsize=7)
    ax.text(len(cols) + 0.38, -0.45, "homeo-\nstat", ha="center", va="bottom", fontsize=7)
    ax.text(-0.08, -0.45, "descent on\n ", ha="right", va="bottom", fontsize=7)
    ax.text(XL, -1.45, "Exact blankets after descent on the couplings", ha="left", va="bottom", fontsize=8)
    ax.legend(handles=[Patch(fc=OC["thing"], label="thing (exact blanket)"), Patch(fc=OC["leak"], label="residual leak"),
                       Patch(fc=OC["isolation"], label="isolation ($I<I^\\circ/4$)"), Patch(fc=OC["fusion"], label="fusion")],
                       loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=2, handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.0, handletextpad=0.4)
    ax.text(XL - 0.05, -1.45, "a", fontweight="bold", fontsize=10, ha="right", va="bottom")
    # (b) Ising: change of h(X|B,Y) against change of G
    bx = fig.add_subplot(gs[0, 1])
    for sz, mk in (("2+2+2", "o"), ("3+2+3", "s")):
        for obj, c in (("G_reg", OC["thing"]), ("hXB_free", OC["fusion"])):
            sy = M[sz]["systems"]
            dG = [x[obj]["G"] - x["init"]["G"] for x in sy]; dh = [x[obj]["hXBY"] - x["init"]["hXBY"] for x in sy]
            bx.scatter(dG, dh, s=6, marker=mk, color=c, alpha=0.55, lw=0)
    xx = np.array([-1.1, 0.3]); bx.plot(xx, -xx, ls="--", color="#555555", lw=0.8)
    bx.axhline(0, color="k", ls=":", lw=0.8)
    bx.text(-1.08, 1.2, "$\\Delta h(X|B)=0$", fontsize=7, color="#555555", va="bottom")
    bx.text(-1.08, 0.06, "Gaussian", fontsize=7, ha="left", va="bottom")
    bx.text(0.32, 1.42, "descent on $G$", color=OC["thing"], fontsize=7, ha="right", va="top")
    bx.text(-1.08, -1.38, "descent on $h(X|B)$", color=OC["fusion"], fontsize=7)
    bx.set_xlim(-1.12, 0.34); bx.set_xticks([-1, -0.5, 0]); bx.set_ylim(-1.5, 1.55)
    bx.set_xlabel("change of leak $G$ (nats)"); bx.set_ylabel("change of $h(X|B,Y)$")
    bx.set_title("Ising: noise term is not constant")
    S.letter(bx, "b", dx=-0.36, dy=1.04)
    # (c) fusion ray
    cx = fig.add_subplot(gs[1, 1])
    for sz, mk in (("2+2+2", "o"), ("3+2+3", "s")):
        a = [r["hXB_exact"] for r in F[sz]]; b = [r["hXB_ray"][-1] for r in F[sz]]
        cx.scatter(a, b, s=6, marker=mk, color=OC["fusion"], alpha=0.6, lw=0)
    cx.plot([0, 0.84], [0, 0.84], ls="--", color="#555555", lw=0.8)
    cx.axhline(np.log(2), color="k", ls=":", lw=0.8); cx.axvline(np.log(2), color="k", ls=":", lw=0.8)
    cx.text(0.03, np.log(2) + 0.02, "ln 2", fontsize=7, va="bottom")
    cx.set_xlim(0, 2.3); cx.set_ylim(0, 1.0)
    cx.set_xlabel("$h(X|B)$ at the exact blanket"); cx.set_ylabel("ray limit of $h(X|B)$")
    cx.set_title("Fusion beats the blanket")
    cx.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=3.5, label="2+2+2"),
                       Line2D([], [], marker="s", ls="", color="k", ms=3.5, label="3+2+3")],
              loc="upper right", ncol=2, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(1.0, 1.03))
    S.letter(cx, "c", dx=-0.36, dy=1.04)
    fig.savefig(os.path.join(out, "fig_dichotomy_nongaussian.pdf")); fig.savefig(os.path.join(out, "fig_dichotomy_nongaussian.png"), dpi=200)
    return fig


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
